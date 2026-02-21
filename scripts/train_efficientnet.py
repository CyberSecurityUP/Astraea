"""Train EfficientNet-B4 on FaceForensics++ for deepfake detection."""

import argparse
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# Reuse dataset from xception training
from train_xception import FaceForensicsDataset, train_epoch, evaluate

from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.RandomApply([
        transforms.Lambda(lambda img: transforms.functional.adjust_sharpness(img, 0.5)),
    ], p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B4 on FaceForensics++")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = timm.create_model("efficientnet_b4", pretrained=True, num_classes=1)
    model = model.to(device)

    train_ds = FaceForensicsDataset(args.data_dir, "train", TRAIN_TRANSFORM)
    val_ds = FaceForensicsDataset(args.data_dir, "val", VAL_TRANSFORM)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=4)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_auc = 0.0
    for epoch in range(args.epochs):
        loss, acc = train_epoch(model, train_loader, criterion, optimizer, device)
        auc = evaluate(model, val_loader, device)
        scheduler.step()
        print(f"Epoch {epoch+1}/{args.epochs} — loss={loss:.4f} acc={acc:.4f} val_auc={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), output_dir / "efficientnet_b4_best.pth")

    print(f"Training complete. Best AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
