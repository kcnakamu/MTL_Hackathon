"""
FedSpike — Model Extraction Attack Detection
Dataset Synthesis Pipeline (v2)

Generates labeled windows of query streams against a small victim MLP.
  Class 0 = normal user queries (including hard negatives)
  Class 1 = extraction attack (Random, JBDA, Knockoff)

Improvements over v1:
  - Gaussian noise on features to prevent trivial memorisation
  - Hard negatives: automated/repetitive normal users that mimic attack patterns
  - Mixed-strategy attack windows: attacker switches method mid-campaign
  - Demo sequence: a long alternating stream for the live dashboard

Output:
  data/X.npy              [N, T, 4]  training dataset
  data/y.npy              [N]         labels
  data/demo_sequence.npy  [D, 4]     single flat stream for demo (one row per query)
  data/demo_labels.npy    [D]         per-query label for demo colouring
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ── Config ───────────────────────────────────────────────────────────────────
WINDOW_SIZE      = 50
N_SAMPLES        = 6000     # total training samples
NOISE_STD        = 0.15     # increased from 0.05 — blurs class boundaries
DEMO_WINDOWS     = 40       # windows in the demo sequence (alternating)
SEED             = 42
DATA_DIR         = "./data"
os.makedirs(DATA_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)


# ── 1. Victim Model ──────────────────────────────────────────────────────────
class VictimMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 64),  nn.ReLU(),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.net(x)

def train_victim():
    print("Training victim model on MNIST...")
    transform = transforms.ToTensor()
    train_ds  = datasets.MNIST(DATA_DIR, train=True,  download=True, transform=transform)
    train_dl  = DataLoader(train_ds, batch_size=256, shuffle=True)
    model     = VictimMLP()
    opt       = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(3):
        for X, y in train_dl:
            opt.zero_grad()
            F.cross_entropy(model(X), y).backward()
            opt.step()
    model.eval()
    print("Victim model trained.\n")
    return model

victim = train_victim()


# ── 2. Baseline Distribution ─────────────────────────────────────────────────
def compute_baseline(n=500):
    ds      = datasets.MNIST(DATA_DIR, train=False, download=True,
                             transform=transforms.ToTensor())
    indices = np.random.choice(len(ds), n, replace=False)
    acc     = torch.zeros(10)
    for i in indices:
        x, _ = ds[i]
        with torch.no_grad():
            acc += F.softmax(victim(x.unsqueeze(0)), dim=-1).squeeze()
    return (acc / n).clamp(min=1e-8)

baseline_probs = compute_baseline()
print("Baseline distribution computed.\n")

mnist_test = datasets.MNIST(DATA_DIR, train=False, download=True,
                             transform=transforms.ToTensor())


# ── 3. Feature Extraction ────────────────────────────────────────────────────
def compute_features(query, prev_query):
    with torch.no_grad():
        logits = victim(query.unsqueeze(0))
        probs  = F.softmax(logits, dim=-1).squeeze().clamp(min=1e-8)

    entropy  = -(probs * probs.log()).sum().item()
    max_conf = probs.max().item()

    q_flat, p_flat = query.flatten(), prev_query.flatten()
    cos_sim = (0.0 if q_flat.norm() < 1e-8 or p_flat.norm() < 1e-8
               else F.cosine_similarity(q_flat.unsqueeze(0),
                                        p_flat.unsqueeze(0)).item())

    kl = F.kl_div(probs.log(), baseline_probs, reduction='sum').item()

    feat = np.array([entropy, max_conf, cos_sim, kl], dtype=np.float32)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def stream_to_window(stream, add_noise=True):
    rows = [compute_features(stream[t], stream[t-1] if t > 0 else stream[t])
            for t in range(len(stream))]
    window = np.stack(rows)
    if add_noise:
        window += np.random.normal(0, NOISE_STD, window.shape).astype(np.float32)
    return window


# ── 4. Query Stream Generators ───────────────────────────────────────────────
def normal_stream(length):
    """Real MNIST images — genuine user traffic."""
    indices = np.random.choice(len(mnist_test), length, replace=False)
    return [mnist_test[i][0] for i in indices]

def degraded_normal_stream(length):
    """
    Real users sending low-quality inputs: heavy noise, blur, occlusion.
    Produces lower confidence and higher entropy — bleeds into attack territory.
    This is the main lever for making the normal class messier.
    """
    stream = []
    for _ in range(length):
        idx   = np.random.randint(len(mnist_test))
        x, _  = mnist_test[idx]
        mode  = np.random.randint(3)
        if mode == 0:
            # Heavy Gaussian noise
            x = (x + torch.randn_like(x) * 0.5).clamp(0, 1)
        elif mode == 1:
            # Random occlusion — black out a random patch
            x   = x.clone()
            r   = np.random.randint(4, 18)
            c   = np.random.randint(4, 18)
            sz  = np.random.randint(6, 14)
            x[:, r:r+sz, c:c+sz] = 0
        else:
            # Interpolate toward uniform (washes out the digit)
            alpha = np.random.uniform(0.4, 0.8)
            x     = alpha * x + (1 - alpha) * 0.5
        stream.append(x)
    return stream

def repetitive_normal_stream(length):
    """
    Automated client querying the same few inputs repeatedly.
    High cosine similarity — mimics JBDA pattern but with normal confidence.
    """
    n_seeds = np.random.randint(2, 5)
    seeds   = [mnist_test[np.random.randint(len(mnist_test))][0]
               for _ in range(n_seeds)]
    return [seeds[i % n_seeds] for i in range(length)]

def adaptive_attack_stream(length):
    """
    Adaptive attacker: searches for inputs that produce high-confidence,
    low-entropy outputs — deliberately mimicking normal user feature values.
    Starts from real images and perturbs AWAY from boundaries.
    This is the hardest attack to detect.
    """
    stream = []
    for _ in range(length):
        idx  = np.random.randint(len(mnist_test))
        x    = mnist_test[idx][0].clone()
        # Take small steps toward higher confidence (away from boundaries)
        x.requires_grad_(True)
        for _ in range(5):
            logits = victim(x.unsqueeze(0))
            probs  = torch.softmax(logits, dim=-1)
            # Maximise max confidence → looks like a normal, easy query
            (-probs.max()).backward()
            with torch.no_grad():
                x = (x - 0.01 * x.grad.sign()).clamp(0, 1)
            x = x.detach().requires_grad_(True)
        stream.append(x.detach())
    return stream

def jbda_stream(length, step_size=0.05):
    """
    Jacobian-Based Dataset Augmentation.
    Slow crawl along gradient direction — very high inter-query similarity.
    """
    idx  = np.random.randint(len(mnist_test))
    x    = mnist_test[idx][0].clone().requires_grad_(True)
    stream = []
    for _ in range(length):
        stream.append(x.detach().clone())
        logits = victim(x.unsqueeze(0))
        logits[0, logits.argmax(dim=1)].backward()
        with torch.no_grad():
            x = (x + step_size * x.grad.sign()).clamp(0, 1)
        x = x.detach().requires_grad_(True)
    return stream

def knockoff_stream(length):
    """Real images + noise, clustering near decision boundaries."""
    stream = []
    for _ in range(length):
        idx  = np.random.randint(len(mnist_test))
        x, _ = mnist_test[idx]
        stream.append((x + torch.randn_like(x) * 0.3).clamp(0, 1))
    return stream

def stealthy_attack_stream(length):
    """
    Stealthy attacker: alternates attack probes with adaptive cover queries
    that look like normal high-confidence traffic.
    """
    stream = []
    while len(stream) < length:
        attack_gen   = [jbda_stream, knockoff_stream][np.random.randint(2)]
        attack_chunk = np.random.randint(3, 8)
        cover_chunk  = np.random.randint(2, 5)
        stream += attack_gen(attack_chunk)
        stream += adaptive_attack_stream(cover_chunk)   # cover looks normal
    return stream[:length]


# ── 5. Generate Training Dataset ─────────────────────────────────────────────
print(f"Generating {N_SAMPLES} training samples (window_size={WINDOW_SIZE})...")

X_list, y_list = [], []

n_per_class        = N_SAMPLES // 2

# Normal class: 40% clean, 30% degraded, 30% repetitive
n_clean            = int(n_per_class * 0.4)
n_degraded         = int(n_per_class * 0.3)
n_repetitive       = n_per_class - n_clean - n_degraded

# Attack class: balanced across 4 strategies
ATTACK_GENS        = [jbda_stream, knockoff_stream,
                      adaptive_attack_stream, stealthy_attack_stream]
n_per_attack       = n_per_class // len(ATTACK_GENS)

# Class 0 — normal (clean real users)
for i in range(n_clean):
    X_list.append(stream_to_window(normal_stream(WINDOW_SIZE)))
    y_list.append(0)
print(f"  Normal (clean):      {n_clean}")

# Class 0 — degraded users (noisy/occluded inputs → lower confidence)
for i in range(n_degraded):
    X_list.append(stream_to_window(degraded_normal_stream(WINDOW_SIZE)))
    y_list.append(0)
print(f"  Normal (degraded):   {n_degraded}")

# Class 0 — repetitive automated clients (high cosine similarity)
for i in range(n_repetitive):
    X_list.append(stream_to_window(repetitive_normal_stream(WINDOW_SIZE)))
    y_list.append(0)
print(f"  Normal (repetitive): {n_repetitive}")

# Class 1 — attacks
for gen in ATTACK_GENS:
    for i in range(n_per_attack):
        X_list.append(stream_to_window(gen(WINDOW_SIZE)))
        y_list.append(1)
    print(f"  Attack ({gen.__name__:<26}): {n_per_attack}")

X = np.stack(X_list).astype(np.float32)
y = np.array(y_list, dtype=np.int64)

perm = np.random.permutation(len(X))
X, y = X[perm], y[perm]

np.save(os.path.join(DATA_DIR, "X.npy"), X)
np.save(os.path.join(DATA_DIR, "y.npy"), y)

nan_count = np.isnan(X).sum()
print(f"\nNaN check: {nan_count} NaN values in X (should be 0)")
print(f"X shape   : {X.shape}")
print(f"y shape   : {y.shape}")
print(f"Class 0   : {(y==0).sum()}  |  Class 1: {(y==1).sum()}")


# ── 6. Generate Demo Sequence ────────────────────────────────────────────────
# A flat stream of feature rows (not windowed) for the live dashboard.
# Alternates between normal and attack blocks of WINDOW_SIZE queries.
print(f"\nGenerating demo sequence ({DEMO_WINDOWS} windows)...")

demo_features = []   # [D*WINDOW_SIZE, 4]
demo_labels   = []   # [D*WINDOW_SIZE] — per-query label for colouring

ATTACK_DEMO_GENS = [adaptive_attack_stream, jbda_stream,
                    knockoff_stream, stealthy_attack_stream]

for i in range(DEMO_WINDOWS):
    if i % 2 == 0:
        stream = normal_stream(WINDOW_SIZE)
        label  = 0
    else:
        gen    = ATTACK_DEMO_GENS[i % len(ATTACK_DEMO_GENS)]
        stream = gen(WINDOW_SIZE)
        label  = 1

    for t in range(len(stream)):
        prev = stream[t-1] if t > 0 else stream[t]
        demo_features.append(compute_features(stream[t], prev))
        demo_labels.append(label)

demo_features = np.stack(demo_features).astype(np.float32)
demo_labels   = np.array(demo_labels, dtype=np.int64)

np.save(os.path.join(DATA_DIR, "demo_sequence.npy"), demo_features)
np.save(os.path.join(DATA_DIR, "demo_labels.npy"),   demo_labels)

print(f"Demo sequence shape : {demo_features.shape}  ({DEMO_WINDOWS} windows × {WINDOW_SIZE} timesteps)")
print(f"Demo labels shape   : {demo_labels.shape}")
print(f"\nAll files saved to {DATA_DIR}/")
