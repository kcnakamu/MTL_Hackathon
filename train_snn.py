"""
FedSpike — Model Extraction Attack Detection
SNN Training Pipeline (v2 — fixed)

Fixes from v1:
  - Feature normalization (zero mean, unit variance)
  - Learnable beta and threshold on LIF neurons
  - Spike rate monitoring to catch collapse early
  - Residual current path so gradients flow even when spikes are sparse
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import snntorch as snn

# ── Config ──────────────────────────────────────────────────────────────────
DATA_DIR       = "./data"
CKPT_DIR       = "./checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)

WINDOW_SIZE    = 50
N_FEATURES     = 4
HIDDEN_SIZE    = 64
BETA           = 0.9

BATCH_SIZE     = 64
EPOCHS         = 30
LR             = 3e-3
VAL_SPLIT      = 0.15
TEST_SPLIT     = 0.15
SEED           = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")


# ── 1. Dataset ───────────────────────────────────────────────────────────────
class QueryWindowDataset(Dataset):
    def __init__(self, X_path, y_path):
        self.X = torch.from_numpy(np.load(X_path))   # [N, T, 4]
        self.y = torch.from_numpy(np.load(y_path))   # [N]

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


# ── 2. Compute Feature Normalisation Stats from Training Set ─────────────────
print("Computing feature normalisation stats...")
all_train_X = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
feat_mean = all_train_X.view(-1, N_FEATURES).mean(dim=0)
feat_std  = all_train_X.view(-1, N_FEATURES).std(dim=0) + 1e-8
print(f"  Feature means : {feat_mean.numpy().round(3)}")
print(f"  Feature stds  : {feat_std.numpy().round(3)}\n")


def normalise(x):
    return (x - feat_mean.to(x.device)) / feat_std.to(x.device)


# ── 3. SNN Architecture ──────────────────────────────────────────────────────
#
# Key fixes vs v1:
#
# a) learn_beta=True, learn_threshold=True — LIF parameters adapt during
#    training so neurons find a firing regime rather than staying silent
#
# b) Residual current path — we pass the raw fc output ALONGSIDE the spike
#    to the next layer. This ensures gradients always flow even when spikes
#    are sparse, avoiding the dead-neuron problem
#
# c) Spike rate is monitored and printed — if it's near 0% the model is
#    collapsing and we catch it immediately

class AttackDetectorSNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(N_FEATURES,      HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE * 2, HIDDEN_SIZE // 2)  # *2: spike + current
        self.fc3 = nn.Linear(HIDDEN_SIZE,     2)                  # *2: spike + current

        # Learnable beta and threshold — neurons adapt to find a firing regime
        self.lif1 = snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True)
        self.lif2 = snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True)

    def forward(self, x):
        """
        x: [batch, T, features] — already normalised
        Returns: logits [batch, 2], spike_rates [2] for monitoring
        """
        T    = x.size(1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        readout_acc  = torch.zeros(x.size(0), 2, device=x.device)
        spike_count1 = 0.0
        spike_count2 = 0.0

        for t in range(T):
            xt = x[:, t, :]

            # Layer 1: linear → LIF + residual current
            cur1       = self.fc1(xt)
            spk1, mem1 = self.lif1(cur1, mem1)
            combined1  = torch.cat([spk1, cur1], dim=-1)   # [batch, HIDDEN*2]

            # Layer 2: linear → LIF + residual current
            cur2       = self.fc2(combined1)
            spk2, mem2 = self.lif2(cur2, mem2)
            combined2  = torch.cat([spk2, cur2], dim=-1)   # [batch, HIDDEN]

            readout_acc  += self.fc3(combined2)
            spike_count1 += spk1.mean().item()
            spike_count2 += spk2.mean().item()

        spike_rates = torch.tensor([spike_count1 / T, spike_count2 / T])
        return readout_acc, spike_rates


model = AttackDetectorSNN().to(device)
print(f"Model parameter count: {sum(p.numel() for p in model.parameters()):,}\n")


# ── 4. Training ──────────────────────────────────────────────────────────────
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    total_sr1, total_sr2, n_batches = 0.0, 0.0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X, y in loader:
            X, y = normalise(X).to(device), y.to(device)

            if train:
                optimizer.zero_grad()

            logits, spike_rates = model(X)
            loss = F.cross_entropy(logits, y)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss  += loss.item() * len(y)
            correct     += (logits.argmax(dim=1) == y).sum().item()
            total       += len(y)
            total_sr1   += spike_rates[0].item()
            total_sr2   += spike_rates[1].item()
            n_batches   += 1

    avg_sr1 = total_sr1 / n_batches
    avg_sr2 = total_sr2 / n_batches
    return total_loss / total, correct / total, avg_sr1, avg_sr2


best_val_acc = 0.0
print(f"{'Ep':>3}  {'TrLoss':>7}  {'TrAcc':>6}  {'VaLoss':>7}  {'VaAcc':>6}  "
      f"{'SR-L1':>6}  {'SR-L2':>6}")
print("─" * 60)

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc, sr1, sr2 = run_epoch(train_dl, train=True)
    va_loss, va_acc, _,   _   = run_epoch(val_dl,   train=False)
    scheduler.step()

    print(f"{epoch:>3}  {tr_loss:>7.4f}  {tr_acc:>5.1%}  "
          f"{va_loss:>7.4f}  {va_acc:>5.1%}  {sr1:>5.1%}  {sr2:>5.1%}")

    if va_acc > best_val_acc:
        best_val_acc = va_acc
        torch.save(model.state_dict(), os.path.join(CKPT_DIR, "snn_best.pt"))


# ── 5. Test Evaluation ───────────────────────────────────────────────────────
print(f"\nBest val acc: {best_val_acc:.2%}")
model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "snn_best.pt"),
                                  map_location=device))

te_loss, te_acc, sr1, sr2 = run_epoch(test_dl, train=False)
print(f"Test accuracy : {te_acc:.2%}   loss: {te_loss:.4f}")
print(f"Spike rates   : layer1={sr1:.1%}  layer2={sr2:.1%}\n")

# Per-class breakdown
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for X, y in test_dl:
        X  = normalise(X).to(device)
        logits, _ = model(X)
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(y)

all_preds  = torch.cat(all_preds)
all_labels = torch.cat(all_labels)

for cls, name in enumerate(["Normal", "Attack"]):
    mask = all_labels == cls
    acc  = (all_preds[mask] == all_labels[mask]).float().mean().item()
    print(f"  {name:>6} accuracy: {acc:.2%}  (n={mask.sum()})")
