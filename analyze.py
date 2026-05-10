"""
FedSpike — Analysis & Visualization Script (plotly version)

Produces analysis/report.html — open in any browser.

Run AFTER both models have been trained:
  pip install plotly scikit-learn scipy
  python analyze.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from scipy.stats import gaussian_kde
import snntorch as snn
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

os.makedirs("analysis", exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
N_FEATURES  = 4
HIDDEN_SIZE = 64
BETA        = 0.9
SEED        = 42
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15
FEAT_NAMES  = ["Entropy", "Max Confidence", "Cosine Similarity", "KL Divergence"]
COLORS      = {0: "#4C9BE8", 1: "#E8714C"}
torch.manual_seed(SEED)


# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("Loading data...")
X = np.load("data/X.npy")   # [N, T, 4]
y = np.load("data/y.npy")   # [N]
X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)

n_total = len(y)
n_test  = int(n_total * TEST_SPLIT)
n_val   = int(n_total * VAL_SPLIT)
n_train = n_total - n_val - n_test

full_ds = TensorDataset(X_t, y_t)
train_ds, val_ds, test_ds = random_split(
    full_ds, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(SEED)
)

all_train_X = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
feat_mean   = all_train_X.view(-1, N_FEATURES).mean(dim=0)
feat_std    = all_train_X.view(-1, N_FEATURES).std(dim=0) + 1e-8

def normalise(x):
    return (x - feat_mean) / feat_std

test_X  = torch.stack([test_ds[i][0] for i in range(len(test_ds))])
test_y  = torch.stack([test_ds[i][1] for i in range(len(test_ds))])
test_yn = test_y.numpy()
test_Xn = normalise(test_X)
print(f"  Samples: {n_total}  |  Test: {n_test}\n")


# ── 2. Models ─────────────────────────────────────────────────────────────────
class AttackDetectorSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1  = nn.Linear(N_FEATURES,      HIDDEN_SIZE)
        self.fc2  = nn.Linear(HIDDEN_SIZE * 2, HIDDEN_SIZE // 2)
        self.fc3  = nn.Linear(HIDDEN_SIZE,     2)
        self.lif1 = snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True)
        self.lif2 = snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True)

    def forward(self, x, return_membrane=False):
        T    = x.size(1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        readout      = torch.zeros(x.size(0), 2)
        sc1 = sc2  = 0.0
        mem1_trace   = []
        for t in range(T):
            xt         = x[:, t, :]
            cur1       = self.fc1(xt)
            spk1, mem1 = self.lif1(cur1, mem1)
            c1         = torch.cat([spk1, cur1], dim=-1)
            cur2       = self.fc2(c1)
            spk2, mem2 = self.lif2(cur2, mem2)
            c2         = torch.cat([spk2, cur2], dim=-1)
            readout   += self.fc3(c2)
            sc1       += spk1.mean().item()
            sc2       += spk2.mean().item()
            if return_membrane:
                mem1_trace.append(mem1[0].detach().numpy().copy())
        sr = torch.tensor([sc1 / T, sc2 / T])
        if return_membrane:
            return readout, sr, np.stack(mem1_trace)
        return readout, sr


class AttackDetectorLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm       = nn.LSTM(N_FEATURES, HIDDEN_SIZE, num_layers=2,
                                  batch_first=True, dropout=0.2)
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 32), nn.ReLU(), nn.Linear(32, 2)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])


print("Loading checkpoints...")
snn_model = AttackDetectorSNN()
snn_model.load_state_dict(torch.load("checkpoints/snn_best.pt", map_location="cpu"))
snn_model.eval()

lstm_model = AttackDetectorLSTM()
lstm_model.load_state_dict(torch.load("checkpoints/lstm_best.pt", map_location="cpu"))
lstm_model.eval()


# ── 3. Predictions ────────────────────────────────────────────────────────────
with torch.no_grad():
    snn_logits,  _ = snn_model(test_Xn)
    snn_preds       = snn_logits.argmax(dim=1).numpy()
    lstm_preds      = lstm_model(test_Xn).argmax(dim=1).numpy()

snn_acc  = (snn_preds  == test_yn).mean()
lstm_acc = (lstm_preds == test_yn).mean()
print(f"SNN  accuracy: {snn_acc:.2%}")
print(f"LSTM accuracy: {lstm_acc:.2%}\n")


# ── 4. Build Plotly Dashboard ─────────────────────────────────────────────────
fig = make_subplots(
    rows=3, cols=4,
    subplot_titles=(
        "Entropy",  "Max Confidence", "Cosine Similarity", "KL Divergence",
        "PCA of Query Windows", "",  "LSTM Confusion Matrix", "SNN Confusion Matrix",
        "Error Rate Breakdown", "",  "SNN Membrane — Normal", "SNN Membrane — Attack",
    ),
    specs=[
        [{"type": "xy"},    {"type": "xy"},    {"type": "xy"},    {"type": "xy"}],
        [{"type": "xy", "colspan": 2}, None,
         {"type": "xy"},    {"type": "xy"}],
        [{"type": "xy", "colspan": 2}, None,
         {"type": "xy"},    {"type": "xy"}],
    ],
    vertical_spacing=0.12,
    horizontal_spacing=0.08,
)
fig.update_layout(
    title_text="FedSpike — Dataset & Model Analysis",
    title_font_size=18,
    height=1400,
    width=1400,
    showlegend=False,
    paper_bgcolor="#f8f9fa",
    plot_bgcolor="#ffffff",
)


# ── Panel 1: Feature Distributions ───────────────────────────────────────────
X_mean = X.mean(axis=1)   # [N, 4]

for fi, fname in enumerate(FEAT_NAMES):
    col = fi + 1
    for cls, label, color in [(0, "Normal", COLORS[0]), (1, "Attack", COLORS[1])]:
        vals = X_mean[y == cls, fi]
        grid = np.linspace(vals.min(), vals.max(), 200)
        try:
            kde  = gaussian_kde(vals)(grid)
        except Exception:
            kde  = np.zeros_like(grid)
        fig.add_trace(
            go.Scatter(x=grid, y=kde, fill="tozeroy", name=label,
                       line=dict(color=color), fillcolor=color,
                       opacity=0.5, showlegend=(fi == 0)),
            row=1, col=col
        )
    fig.update_xaxes(title_text="Mean value per window", row=1, col=col)
    fig.update_yaxes(title_text="Density", row=1, col=col)


# ── Panel 2: PCA ─────────────────────────────────────────────────────────────
idx_sub = np.random.choice(len(X), min(2000, len(X)), replace=False)
pca     = PCA(n_components=2)
X_pca   = pca.fit_transform(X.reshape(len(X), -1)[idx_sub])
y_sub   = y[idx_sub]

for cls, label, color in [(0, "Normal", COLORS[0]), (1, "Attack", COLORS[1])]:
    mask = y_sub == cls
    fig.add_trace(
        go.Scatter(
            x=X_pca[mask, 0], y=X_pca[mask, 1],
            mode="markers", name=label,
            marker=dict(color=color, size=4, opacity=0.4),
            showlegend=True,
        ),
        row=2, col=1
    )
fig.update_xaxes(
    title_text=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)", row=2, col=1
)
fig.update_yaxes(
    title_text=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)", row=2, col=1
)


# ── Panel 3: Confusion Matrices ───────────────────────────────────────────────
for mi, (name, preds, acc, col) in enumerate([
    ("LSTM", lstm_preds, lstm_acc, 3),
    ("SNN",  snn_preds,  snn_acc,  4),
]):
    cm      = confusion_matrix(test_yn, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    labels  = ["Normal", "Attack"]

    fig.add_trace(
        go.Heatmap(
            z=cm_norm[::-1],
            x=labels, y=labels[::-1],
            colorscale="Blues", zmin=0, zmax=1,
            text=[[f"{cm[::-1][r,c]}\n({cm_norm[::-1][r,c]:.0%})"
                   for c in range(2)] for r in range(2)],
            texttemplate="%{text}",
            textfont=dict(size=13),
            showscale=False,
        ),
        row=2, col=col
    )
    fig.update_xaxes(title_text="Predicted", row=2, col=col)
    fig.update_yaxes(title_text="Actual",    row=2, col=col)
    fig.layout.annotations[4 + mi].text = f"{name} — Acc: {acc:.2%}"


# ── Panel 4: Error Breakdown ──────────────────────────────────────────────────
bar_labels = ["True Neg Rate\n(normal→normal)", "True Pos Rate\n(attack→attack)",
              "False Pos Rate\n(normal→attack)", "False Neg Rate\n(attack→normal)"]

def rates(preds):
    tn = ((preds==0)&(test_yn==0)).sum()
    fp = ((preds==1)&(test_yn==0)).sum()
    fn = ((preds==0)&(test_yn==1)).sum()
    tp = ((preds==1)&(test_yn==1)).sum()
    return [
        tn/(tn+fp) if (tn+fp) else 0,
        tp/(tp+fn) if (tp+fn) else 0,
        fp/(tn+fp) if (tn+fp) else 0,
        fn/(tp+fn) if (tp+fn) else 0,
    ]

lstm_rates = rates(lstm_preds)
snn_rates  = rates(snn_preds)

for name, vals, color in [("LSTM", lstm_rates, COLORS[0]), ("SNN", snn_rates, COLORS[1])]:
    fig.add_trace(
        go.Bar(name=name, x=bar_labels, y=vals,
               marker_color=color, opacity=0.85,
               text=[f"{v:.3f}" for v in vals],
               textposition="outside",
               showlegend=True),
        row=3, col=1
    )
fig.update_yaxes(range=[0, 1.15], title_text="Rate", row=3, col=1)
fig.update_layout(barmode="group")


# ── Panel 5: SNN Membrane Traces ──────────────────────────────────────────────
normal_idx = np.where(test_yn == 0)[0][0]
attack_idx = np.where(test_yn == 1)[0][0]

def membrane_trace(idx):
    x_in = normalise(test_X[idx].unsqueeze(0))
    with torch.no_grad():
        _, _, mem = snn_model(x_in, return_membrane=True)
    return mem   # [T, 64]

mem_n = membrane_trace(normal_idx)
mem_a = membrane_trace(attack_idx)
T     = mem_n.shape[0]
ts    = list(range(T))
PALETTE = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b"]

for ni in range(6):
    fig.add_trace(
        go.Scatter(x=ts, y=mem_n[:, ni].tolist(),
                   mode="lines", line=dict(color=PALETTE[ni], width=1.2),
                   opacity=0.7, showlegend=False),
        row=3, col=3
    )
    fig.add_trace(
        go.Scatter(x=ts, y=mem_a[:, ni].tolist(),
                   mode="lines", line=dict(color=PALETTE[ni], width=1.2),
                   opacity=0.7, showlegend=False),
        row=3, col=4
    )

for col in [3, 4]:
    fig.update_xaxes(title_text="Timestep (query #)", row=3, col=col)
    fig.update_yaxes(title_text="Membrane potential",  row=3, col=col)


# ── Save ──────────────────────────────────────────────────────────────────────
out = "analysis/report.html"
pio.write_html(fig, out, include_plotlyjs="cdn")
print(f"Saved → {out}")
print("Open in any browser — no extra dependencies needed.")
