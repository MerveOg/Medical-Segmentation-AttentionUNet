import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from torch.utils.tensorboard import SummaryWriter
from medsegbench import ChaseDB1MSBench
import os
from PIL import Image
import numpy as np
from torchvision.utils import make_grid
import torchvision
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, jaccard_score
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt  

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(AttentionUNet, self).__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.attention_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for feature in features:
            self.encoder.append(self.double_conv(in_channels, feature))
            in_channels = feature

        self.bottleneck = self.double_conv(features[-1], features[-1]*2)

        for feature in reversed(features):
            self.decoder.append(nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2))
            self.attention_blocks.append(AttentionGate(F_g=feature, F_l=feature, F_int=feature // 2))
            self.decoder.append(self.double_conv(feature*2, feature))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for i in range(0, len(self.decoder), 2):
            x = self.decoder[i](x) 
            skip = skips[i // 2]
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            skip = self.attention_blocks[i // 2](g=x, x=skip) 
            x = torch.cat((skip, x), dim=1)
            x = self.decoder[i + 1](x)

        return torch.sigmoid(self.final_conv(x))

    def double_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = preds.view(-1)
        targets = targets.view(-1)
        intersection = (preds * targets).sum()
        dice = (2. * intersection + self.smooth) / (preds.sum() + targets.sum() + self.smooth)
        return 1 - dice

class DiceBCELoss(nn.Module):
    def __init__(self):
        super(DiceBCELoss, self).__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()

    def forward(self, preds, targets):
        return self.bce(preds, targets) + self.dice(preds, targets)

class AlbumentationsWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, mask = self.dataset[idx]
        img = np.array(img)
        mask = np.array(mask)
        augmented = self.transform(image=img, mask=mask)
        return augmented['image'], augmented['mask'].unsqueeze(0).float() / 255.0

MEAN = [0.4474, 0.1618, 0.0282]
STD = [0.3373, 0.1378, 0.0343]

train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])

def denormalize(tensor):
    tensor = tensor.clone()
    if tensor.dim() == 3: 
        for t, m, s in zip(tensor, MEAN, STD):
            t.mul_(s).add_(m)
    elif tensor.dim() == 4:  
        for i in range(tensor.size(0)):
            for t, m, s in zip(tensor[i], MEAN, STD):
                t.mul_(s).add_(m)
    
    tensor.clamp_(0, 1)
    return tensor

train_dataset = ChaseDB1MSBench(split="train", size=256, download=True)
val_dataset = ChaseDB1MSBench(split="val", size=256, download=True)
test_dataset = ChaseDB1MSBench(split="test", size=256, download=True)

train_dataset = AlbumentationsWrapper(train_dataset, train_transform)
val_dataset = AlbumentationsWrapper(val_dataset, val_transform)
test_dataset = AlbumentationsWrapper(test_dataset, val_transform)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=1)
test_loader = DataLoader(test_dataset, batch_size=1)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = AttentionUNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = DiceBCELoss()

log_dir = "runs/Segmentation" + datetime.now().strftime("%Y%m%d-%H%M%S")
writer = SummaryWriter(log_dir)

best_val_loss = float("inf")
best_epoch = -1

def train_fn(epoch):
    model.train()
    epoch_loss = 0
    correct = 0
    total = 0
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        preds = model(x)
        loss = criterion(preds, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        preds_class = (preds > 0.5).float()
        correct += (preds_class == y).sum().item()
        total += torch.numel(y)

    acc = correct / total
    writer.add_scalar("Loss/train", epoch_loss / len(train_loader), epoch)
    writer.add_scalar("Accuracy/train", acc, epoch)

def validate_fn(epoch):
    global best_val_loss, best_epoch
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    all_inputs = []
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for idx, (x, y) in enumerate(val_loader):
            x, y = x.to(device), y.to(device)
            preds = model(x)
            loss = criterion(preds, y)
            val_loss += loss.item()
            preds_class = (preds > 0.5).float()
            correct += (preds_class == y).sum().item()
            total += torch.numel(y)
            all_inputs.append(x.cpu())
            all_preds.append(preds_class.cpu())
            all_targets.append(y.cpu())
    
    val_loss = val_loss / len(val_loader)
    val_acc = correct / total
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Accuracy/val", val_acc, epoch)

    num_images = min(2, len(all_inputs))
    inputs = torch.cat(all_inputs)[:num_images]
    preds = torch.cat(all_preds)[:num_images]
    targets = torch.cat(all_targets)[:num_images]

    inputs_denorm = denormalize(inputs)
    
    images = []
    for i in range(num_images):
        images.extend([
            inputs_denorm[i], 
            preds[i].repeat(3, 1, 1), 
            targets[i].repeat(3, 1, 1) 
        ])

    grid = make_grid(images, nrow=3, normalize=False, padding=20)
    writer.add_image(f"Epoch_{epoch:03d}_input_pred_target", grid, global_step=epoch)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        torch.save(model.state_dict(), "best_model.pth")

def evaluate_on_testset(model_path="best_model.pth"):
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    all_preds = []
    all_targets = []
    all_inputs = []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x)
            preds_class = (preds > 0.5).float()
            all_preds.append(preds_class.cpu().numpy())
            all_targets.append(y.cpu().numpy())
            all_inputs.append(x.cpu())

    all_preds_flat = np.concatenate([p.flatten() for p in all_preds]).astype(np.uint8)
    all_targets_flat = np.concatenate([t.flatten() for t in all_targets]).astype(np.uint8)

    acc = accuracy_score(all_targets_flat, all_preds_flat)
    prec = precision_score(all_targets_flat, all_preds_flat, zero_division=1)
    rec = recall_score(all_targets_flat, all_preds_flat, zero_division=1)
    f1 = f1_score(all_targets_flat, all_preds_flat, zero_division=1)
    iou = jaccard_score(all_targets_flat, all_preds_flat, zero_division=1)

    print("\n🔍 Test Results:")
    print(f"Accuracy       : {acc:.4f}")
    print(f"Precision (PRE): {prec:.4f}")
    print(f"Recall (REC)   : {rec:.4f}")
    print(f"F1-Score (F1)  : {f1:.4f}")
    print(f"IOU            : {iou:.4f}")

    writer.add_scalar("Test/Accuracy", acc)
    writer.add_scalar("Test/Precision", prec)
    writer.add_scalar("Test/Recall", rec)
    writer.add_scalar("Test/F1_Score", f1)
    writer.add_scalar("Test/IOU", iou)

    num_images = min(3, len(test_dataset))
    test_inputs = []
    test_preds = []
    test_targets = []
    
    for i in range(num_images):
        input_img, target = test_dataset[i]
        input_img = input_img.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(input_img)
        pred_class = (pred > 0.5).float()
        
        test_inputs.append(input_img.cpu())
        test_preds.append(pred_class.cpu())
        test_targets.append(target.unsqueeze(0).cpu())
    
    test_inputs = torch.cat(test_inputs)
    test_preds = torch.cat(test_preds)
    test_targets = torch.cat(test_targets)

    inputs_denorm = denormalize(test_inputs)
    
    images = []
    for i in range(num_images):
        images.extend([
            inputs_denorm[i], 
            test_preds[i].repeat(3, 1, 1),
            test_targets[i].repeat(3, 1, 1)
        ])

    grid = make_grid(images, nrow=3, normalize=False, padding=20)
    plt.figure(figsize=(15, 5 * num_images))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("test_samples.png")
    plt.close()

for epoch in range(1, 151):
    print(f"Epoch {epoch}/150")
    train_fn(epoch)
    validate_fn(epoch)

evaluate_on_testset()
writer.close()
print(f"Best model epoch {best_epoch}, (Validation Loss: {best_val_loss:.4f}).")