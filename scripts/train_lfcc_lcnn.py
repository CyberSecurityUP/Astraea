"""Train LFCC+LCNN audio anti-spoofing model on ASVspoof 2019."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score

from astraea.models.audio.lfcc_lcnn import LightCNN, extract_lfcc


class ASVspoofDataset(Dataset):
    """Dataset loader for ASVspoof 2019 LA."""

    def __init__(self, root: str, protocol_file: str, max_length: int = 64000):
        self.root = Path(root)
        self.max_length = max_length
        self.samples = []
        with open(protocol_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    utt_id = parts[1]
                    label = 0 if parts[4] == "bonafide" else 1
                    self.samples.append((utt_id, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        utt_id, label = self.samples[idx]
        import soundfile as sf
        audio, sr = sf.read(self.root / f"{utt_id}.flac")
        if len(audio) > self.max_length:
            audio = audio[:self.max_length]
        else:
            audio = np.pad(audio, (0, self.max_length - len(audio)))
        lfcc = extract_lfcc(audio.astype(np.float32), sr)
        tensor = torch.FloatTensor(lfcc).unsqueeze(0)  # (1, freq, time)
        return tensor, torch.tensor(label, dtype=torch.float32)


def compute_eer(scores, labels):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return (fpr[idx] + fnr[idx]) / 2


def main():
    parser = argparse.ArgumentParser(description="Train LFCC+LCNN on ASVspoof 2019")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--protocol", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = LightCNN(input_channels=1).to(device)
    dataset = ASVspoofDataset(args.data_dir, args.protocol)
    n_val = len(dataset) // 5
    train_ds, val_ds = torch.utils.data.random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    best_eer = 1.0
    for epoch in range(args.epochs):
        model.train()
        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(feats).squeeze()
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        all_scores, all_labels = [], []
        with torch.no_grad():
            for feats, labels in val_loader:
                out = model(feats.to(device)).squeeze()
                all_scores.extend(torch.sigmoid(out).cpu().tolist())
                all_labels.extend(labels.tolist())
        eer = compute_eer(all_scores, all_labels)
        print(f"Epoch {epoch+1}/{args.epochs} — EER={eer:.4f}")
        if eer < best_eer:
            best_eer = eer
            torch.save(model.state_dict(), output_dir / "lfcc_lcnn_best.pth")

    print(f"Training complete. Best EER: {best_eer:.4f}")


if __name__ == "__main__":
    main()
