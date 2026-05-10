"""
FedSpike — Model Extraction Attack Detection
Baseline Neural Network (LSTM)

A standard LSTM classifier over the same [N, T, 4] dataset.
Use this as a baseline to compare against the SNN.

Input:  data/X.npy  [N, T, 4]  float32
        data/y.npy  [N]         int64

Output: checkpoints/lstm_best.pt
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR    = "./data"
CKPT_DIR    = "./checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

N_FEATURES  = 4
HIDDEN_SIZE = 64
BATCH_SIZE  = 64
EPOCHS      = 30
LR          = 3e-3
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15
SEED        = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")


# ── 1. Dataset ───────────────────────────────────────────────────────────────
class QueryWindowDataset(Dataset):
    def __init__(self, X_path, y_path):
        self.X = torch.from_numpy(np.load(X_path))
        self.y = torch.from_numpy(np.load(y_path))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

full_ds = QueryWindowDataset(
    os.path.join(DATA_DIR, "X.npy"),
    os.path.join(DATA_DIR, "y.npy")
)

n_total = len(full_ds)
n_test  = int(n_total * TEST_SPLIT)
n_val   = int(n_total * VAL_SPLIT)
n_train = n_total - n_val - n_test

train_ds, val_ds, test_ds = random_split(
    full_ds, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(SEED)
)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

print(f"Dataset splits — Train: {n_train}  Val: {n_val}  Test: {n_test}\n")


# ── 2. Normalisation ─────────────────────────────────────────────────────────
all_train_X = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
feat_mean   = all_train_X.view(-1, N_FEATURES).mean(dim=0)
feat_std    = all_train_X.view(-1, N_FEATURES).std(dim=0) + 1e-8

def normalise(x):
    return (x - feat_mean.to(x.device)) / feat_std.to(x.device)


# ── 3. Model ─────────────────────────────────────────────────────────────────
#
# LSTM processes the 50-timestep window sequentially, maintaining a hidden
# state across steps — the standard baseline for temporal classification.
# The final hidden state is passed to a linear classifier.

class AttackDetectorLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=N_FEATURES,
            hidden_size=HIDDEN_SIZE,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        # x: [batch, T, features]
        out, _ = self.lstm(x)       # [batch, T, hidden]
        last    = out[:, -1, :]     # take final timestep: [batch, hidden]
        return self.classifier(last)


model = AttackDetectorLSTM().to(device)
print(f"Model parameter count: {sum(p.numel() for p in model.parameters()):,}\n")


# ── 4. Training ──────────────────────────────────────────────────────────────
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X, y in loader:
            X, y = normalise(X).to(device), y.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(X)
            loss   = F.cross_entropy(logits, y)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item() * len(y)
            correct    += (logits.argmax(dim=1) == y).sum().item()
            total      += len(y)

    return total_loss / total, correct / total


best_val_acc = 0.0
print(f"{'Ep':>3}  {'TrLoss':>7}  {'TrAcc':>6}  {'VaLoss':>7}  {'VaAcc':>6}")
print("─" * 45)

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_dl, train=True)
    va_loss, va_acc = run_epoch(val_dl,   train=False)
    scheduler.step()

    print(f"{epoch:>3}  {tr_loss:>7.4f}  {tr_acc:>5.1%}  {va_loss:>7.4f}  {va_acc:>5.1%}")

    if va_acc > best_val_acc:
        best_val_acc = va_acc
        torch.save(model.state_dict(), os.path.join(CKPT_DIR, "lstm_best.pt"))


# ── 5. Test Evaluation ───────────────────────────────────────────────────────
print(f"\nBest val acc: {best_val_acc:.2%}")
model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "lstm_best.pt"),
                                  map_location=device))

te_loss, te_acc = run_epoch(test_dl, train=False)
print(f"Test accuracy : {te_acc:.2%}   loss: {te_loss:.4f}\n")

# Per-class breakdown
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for X, y in test_dl:
        X = normalise(X).to(device)
        all_preds.append(model(X).argmax(dim=1).cpu())
        all_labels.append(y)

all_preds  = torch.cat(all_preds)
all_labels = torch.cat(all_labels)

for cls, name in enumerate(["Normal", "Attack"]):
    mask = all_labels == cls
    acc  = (all_preds[mask] == all_labels[mask]).float().mean().item()
    print(f"  {name:>6} accuracy: {acc:.2%}  (n={mask.sum()})")
