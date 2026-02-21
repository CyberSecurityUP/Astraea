"""Train XceptionNet baseline on FaceForensics++ for deepfake detection."""

import argparse
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import roc_auc_score
import numpy as np
from PIL import Image


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class FaceForensicsDataset(Dataset):
    """Dataset loader for FaceForensics++ face crops."""

    def __init__(self, root: str, split: str = "train", transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []
        # Expect structure: root/{real,fake}/{split}/*.png
        for label, dirname in [(0, "real"), (1, "fake")]:
            dir_path = self.root / dirname / split
            if dir_path.exists():
                for img_path in sorted(dir_path.glob("*.png")):
                    self.samples.append((str(img_path), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_scores, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images).squeeze()
        scores = torch.sigmoid(outputs).cpu().numpy()
        all_scores.extend(scores.tolist() if scores.ndim > 0 else [scores.item()])
        all_labels.extend(labels.numpy().tolist())
    auc = roc_auc_score(all_labels, all_scores) if len(set(all_labels)) > 1 else 0.0
    return auc


def main():
    parser = argparse.ArgumentParser(description="Train XceptionNet on FaceForensics++")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to FF++ face crops")
    parser.add_argument("--output-dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = timm.create_model("xception", pretrained=True, num_classes=1)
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
            torch.save(model.state_dict(), output_dir / "xception_best.pth")
            print(f"  → Saved best model (AUC={auc:.4f})")

    print(f"Training complete. Best AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
