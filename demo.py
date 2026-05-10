"""
FedSpike — Live Demo Dashboard

Real-time visualization of the SNN detecting model extraction attacks.

Install:
  pip install dash dash-bootstrap-components

Run:
  python demo.py
  Open http://127.0.0.1:8050 in your browser
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split
import snntorch as snn

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

# ── Config (must match train_snn.py) ─────────────────────────────────────────
N_FEATURES  = 4
HIDDEN_SIZE = 64
BETA        = 0.9
WINDOW_SIZE = 50
SEED        = 42
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15
FEAT_NAMES  = ["Entropy", "Max Confidence", "Cosine Similarity", "KL Divergence"]
FEAT_COLORS = ["#7F77DD", "#1D9E75", "#BA7517", "#D85A30"]
INTERVAL_MS = 150   # ms between each incoming query tick


# ── Load normalisation stats from training data ───────────────────────────────
print("Loading data and model...")
X_all = np.load("data/X.npy")
y_all = np.load("data/y.npy")
X_t   = torch.from_numpy(X_all)
y_t   = torch.from_numpy(y_all)

full_ds = TensorDataset(X_t, y_t)
n_total = len(y_all)
n_test  = int(n_total * TEST_SPLIT)
n_val   = int(n_total * VAL_SPLIT)
n_train = n_total - n_val - n_test
train_ds, _, _ = torch.utils.data.random_split(
    full_ds, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(SEED)
)
all_train_X = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
feat_mean   = all_train_X.view(-1, N_FEATURES).mean(dim=0)
feat_std    = all_train_X.view(-1, N_FEATURES).std(dim=0) + 1e-8

def normalise(x):
    return (x - feat_mean) / feat_std


# ── Load demo sequence ────────────────────────────────────────────────────────
# demo_sequence: [D, 4] — flat stream of feature rows
# demo_labels:   [D]    — ground truth per query (0=normal, 1=attack)
demo_seq    = np.load("data/demo_sequence.npy").astype(np.float32)  # [D, 4]
demo_labels = np.load("data/demo_labels.npy")                        # [D]
N_DEMO      = len(demo_seq)
print(f"  Demo sequence: {N_DEMO} queries ({N_DEMO // WINDOW_SIZE} windows)")


# ── SNN model ─────────────────────────────────────────────────────────────────
class AttackDetectorSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1  = nn.Linear(N_FEATURES,      HIDDEN_SIZE)
        self.fc2  = nn.Linear(HIDDEN_SIZE * 2, HIDDEN_SIZE // 2)
        self.fc3  = nn.Linear(HIDDEN_SIZE,     2)
        self.lif1 = snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True)
        self.lif2 = snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True)

    def forward(self, x, return_spikes=False):
        """x: [1, T, 4] — single normalised window"""
        T    = x.size(1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        readout     = torch.zeros(1, 2)
        sc1 = sc2   = 0.0
        spk1_trace  = []
        mem1_trace  = []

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
            if return_spikes:
                spk1_trace.append(spk1[0, :8].detach().numpy())
                mem1_trace.append(mem1[0, :8].detach().numpy())

        sr = [sc1 / T, sc2 / T]
        if return_spikes:
            return readout, sr, np.stack(spk1_trace), np.stack(mem1_trace)
        return readout, sr


model = AttackDetectorSNN()
model.load_state_dict(torch.load("checkpoints/snn_best.pt", map_location="cpu"))
model.eval()
print("  Model loaded.\n")


# ── Precompute window-level predictions for the demo sequence ─────────────────
# We slide non-overlapping windows of WINDOW_SIZE across demo_seq
n_windows   = N_DEMO // WINDOW_SIZE
win_preds   = []   # predicted class per window
win_scores  = []   # attack probability per window
win_sr1     = []   # spike rate layer 1
win_sr2     = []   # spike rate layer 2
win_spikes  = []   # spike trains [T, 8] per window
win_mem     = []   # membrane traces [T, 8] per window
win_truth   = []   # ground truth label per window

for w in range(n_windows):
    seg     = demo_seq[w * WINDOW_SIZE : (w + 1) * WINDOW_SIZE]          # [T, 4]
    x_t     = torch.from_numpy(seg).unsqueeze(0)                          # [1, T, 4]
    x_n     = normalise(x_t)
    with torch.no_grad():
        logits, sr, spk_tr, mem_tr = model(x_n, return_spikes=True)
    probs = torch.softmax(logits, dim=-1)[0]
    win_preds.append(int(logits.argmax()))
    win_scores.append(float(probs[1]))
    win_sr1.append(sr[0])
    win_sr2.append(sr[1])
    win_spikes.append(spk_tr)      # [T, 8]
    win_mem.append(mem_tr)         # [T, 8]
    win_truth.append(int(demo_labels[w * WINDOW_SIZE]))

print(f"Precomputed {n_windows} windows.")
print(f"  Attack windows detected: {sum(win_preds)}/{sum(win_truth)} (pred/truth)")


# ── Dash app ──────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
app.title = "FedSpike — Live Demo"

CARD = {"background": "#1e2130", "border": "1px solid #2e3250",
        "borderRadius": "12px", "padding": "16px", "marginBottom": "12px"}

app.layout = dbc.Container([

    # ── Header ────────────────────────────────────────────────────────────────
    dbc.Row([
        dbc.Col([
            html.H3("FedSpike", style={"color": "#7F77DD", "marginBottom": "2px",
                                        "fontWeight": "600"}),
            html.P("Real-time model extraction attack detection · SNN gateway",
                   style={"color": "#888", "marginTop": 0, "fontSize": "13px"}),
        ], width=7),
        dbc.Col([
            dbc.Row([
                dbc.Col(dbc.Button("▶  Start", id="btn-play", color="primary",
                                   size="sm", style={"width": "100%"}), width=4),
                dbc.Col(dbc.Button("⏸  Pause", id="btn-pause", color="secondary",
                                   size="sm", style={"width": "100%"}), width=4),
                dbc.Col(dbc.Button("↺  Reset", id="btn-reset", color="warning",
                                   size="sm", style={"width": "100%"}), width=4),
            ], className="g-1"),
        ], width=5, className="d-flex align-items-center"),
    ], className="mb-3 mt-3"),

    # ── Alert banner (hidden by default) ─────────────────────────────────────
    html.Div(id="alert-banner", children=[
        html.Div("⚠  ATTACK DETECTED — Model extraction in progress",
                 style={"background": "#8B0000", "color": "#FFB3B3",
                        "borderRadius": "8px", "padding": "10px 16px",
                        "fontWeight": "600", "fontSize": "15px",
                        "textAlign": "center", "marginBottom": "12px",
                        "border": "1px solid #CC0000"})
    ], style={"display": "none"}),

    # ── Top row: suspicion meter + window info ────────────────────────────────
    dbc.Row([
        dbc.Col([
            html.Div([
                html.P("Suspicion score", style={"color": "#888", "fontSize": "12px",
                                                  "marginBottom": "4px"}),
                dcc.Graph(id="gauge", config={"displayModeBar": False},
                          style={"height": "180px"}),
            ], style=CARD),
        ], width=4),
        dbc.Col([
            html.Div([
                html.P("Window history — attack probability",
                       style={"color": "#888", "fontSize": "12px", "marginBottom": "4px"}),
                dcc.Graph(id="history-chart", config={"displayModeBar": False},
                          style={"height": "180px"}),
            ], style=CARD),
        ], width=8),
    ]),

    # ── Feature stream ────────────────────────────────────────────────────────
    dbc.Row([
        dbc.Col([
            html.Div([
                html.P("Incoming query features (last 50 queries)",
                       style={"color": "#888", "fontSize": "12px", "marginBottom": "4px"}),
                dcc.Graph(id="feature-stream", config={"displayModeBar": False},
                          style={"height": "200px"}),
            ], style=CARD),
        ]),
    ]),

    # ── SNN internals ─────────────────────────────────────────────────────────
    dbc.Row([
        dbc.Col([
            html.Div([
                html.P("SNN layer 1 — spike raster (8 neurons)",
                       style={"color": "#888", "fontSize": "12px", "marginBottom": "4px"}),
                dcc.Graph(id="spike-raster", config={"displayModeBar": False},
                          style={"height": "180px"}),
            ], style=CARD),
        ], width=6),
        dbc.Col([
            html.Div([
                html.P("SNN layer 1 — membrane potential (8 neurons)",
                       style={"color": "#888", "fontSize": "12px", "marginBottom": "4px"}),
                dcc.Graph(id="membrane", config={"displayModeBar": False},
                          style={"height": "180px"}),
            ], style=CARD),
        ], width=6),
    ]),

    # ── Status bar ────────────────────────────────────────────────────────────
    html.Div([
        html.Span(id="status-text",
                  style={"color": "#666", "fontSize": "12px"})
    ], style={"textAlign": "center", "paddingBottom": "12px"}),

    # ── State + timer ─────────────────────────────────────────────────────────
    dcc.Store(id="store", data={"window_idx": 0, "running": False,
                                 "history_scores": [], "history_truth": []}),
    dcc.Interval(id="interval", interval=INTERVAL_MS * WINDOW_SIZE,
                 n_intervals=0, disabled=True),

], fluid=True, style={"maxWidth": "1100px", "margin": "0 auto",
                       "backgroundColor": "#12141f", "minHeight": "100vh",
                       "padding": "0 16px"})


# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(
    Output("store", "data"),
    Output("interval", "disabled"),
    Input("btn-play",  "n_clicks"),
    Input("btn-pause", "n_clicks"),
    Input("btn-reset", "n_clicks"),
    Input("interval",  "n_intervals"),
    State("store", "data"),
    prevent_initial_call=True,
)
def update_state(play, pause, reset, n_intervals, store):
    ctx = dash.callback_context.triggered[0]["prop_id"]

    if "btn-play" in ctx:
        store["running"] = True
        return store, False

    if "btn-pause" in ctx:
        store["running"] = False
        return store, True

    if "btn-reset" in ctx:
        return {"window_idx": 0, "running": False,
                "history_scores": [], "history_truth": []}, True

    # Interval tick — advance one window
    if "interval" in ctx and store["running"]:
        w = store["window_idx"]
        if w < n_windows:
            store["history_scores"].append(win_scores[w])
            store["history_truth"].append(win_truth[w])
            store["window_idx"] = w + 1
        else:
            store["running"] = False
            return store, True

    return store, not store["running"]


@app.callback(
    Output("gauge",          "figure"),
    Output("history-chart",  "figure"),
    Output("feature-stream", "figure"),
    Output("spike-raster",   "figure"),
    Output("membrane",       "figure"),
    Output("alert-banner",   "style"),
    Output("status-text",    "children"),
    Input("store", "data"),
)
def update_charts(store):
    w       = store["window_idx"]
    scores  = store["history_scores"]
    truths  = store["history_truth"]
    running = store["running"]

    # Current window data
    w_idx   = max(0, w - 1)
    score   = win_scores[w_idx]  if w > 0 else 0.0
    pred    = win_preds[w_idx]   if w > 0 else 0
    truth   = win_truth[w_idx]   if w > 0 else 0
    spk_tr  = win_spikes[w_idx]  if w > 0 else np.zeros((WINDOW_SIZE, 8))
    mem_tr  = win_mem[w_idx]     if w > 0 else np.zeros((WINDOW_SIZE, 8))
    sr1     = win_sr1[w_idx]     if w > 0 else 0.0

    # Feature stream from the current window's raw queries
    feat_seg = demo_seq[w_idx * WINDOW_SIZE : (w_idx + 1) * WINDOW_SIZE]
    ts       = list(range(WINDOW_SIZE))

    is_attack    = pred == 1
    gauge_color  = "#E8714C" if is_attack else "#4C9BE8"
    alert_style  = {"display": "block"} if is_attack else {"display": "none"}

    # ── Gauge ─────────────────────────────────────────────────────────────────
    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        number={"suffix": "%", "font": {"size": 28,
                "color": gauge_color}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#444",
                     "tickfont": {"color": "#666", "size": 10}},
            "bar": {"color": gauge_color, "thickness": 0.3},
            "bgcolor": "#1e2130",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  50], "color": "#1a1e2e"},
                {"range": [50, 75], "color": "#2a1e1a"},
                {"range": [75, 100], "color": "#3a1a1a"},
            ],
            "threshold": {"line": {"color": "#E8714C", "width": 2},
                          "thickness": 0.75, "value": 50},
        },
        title={"text": "Attack probability",
               "font": {"color": "#666", "size": 12}},
    ))
    gauge_fig.update_layout(
        paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
        margin=dict(l=20, r=20, t=30, b=10), height=180,
        font={"color": "#ccc"},
    )

    # ── History chart ──────────────────────────────────────────────────────────
    hist_fig = go.Figure()
    if scores:
        x_hist = list(range(len(scores)))
        # shade attack ground truth regions
        for i, t in enumerate(truths):
            if t == 1:
                hist_fig.add_vrect(x0=i-0.5, x1=i+0.5,
                                   fillcolor="rgba(232,113,76,0.12)",
                                   layer="below", line_width=0)
        hist_fig.add_trace(go.Scatter(
            x=x_hist, y=scores, mode="lines",
            line=dict(color="#7F77DD", width=2),
            fill="tozeroy", fillcolor="rgba(127,119,221,0.15)",
            name="attack prob",
        ))
        hist_fig.add_hline(y=0.5, line_dash="dot",
                           line_color="#E8714C", line_width=1, opacity=0.6)

    hist_fig.update_layout(
        paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
        margin=dict(l=40, r=10, t=10, b=30), height=180,
        xaxis=dict(color="#555", gridcolor="#252840",
                   title="Window #", title_font=dict(size=10)),
        yaxis=dict(color="#555", gridcolor="#252840", range=[0, 1],
                   title="Score", title_font=dict(size=10)),
        showlegend=False,
    )

    # ── Feature stream ─────────────────────────────────────────────────────────
    feat_fig = go.Figure()
    for fi, (name, color) in enumerate(zip(FEAT_NAMES, FEAT_COLORS)):
        vals = feat_seg[:, fi].tolist()
        # Normalise to [0,1] for display
        mn, mx = min(vals), max(vals)
        norm   = [(v - mn) / (mx - mn + 1e-8) for v in vals]
        feat_fig.add_trace(go.Scatter(
            x=ts, y=norm, mode="lines", name=name,
            line=dict(color=color, width=1.2), opacity=0.85,
        ))

    feat_fig.update_layout(
        paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
        margin=dict(l=40, r=10, t=10, b=30), height=200,
        xaxis=dict(color="#555", gridcolor="#252840",
                   title="Query #", title_font=dict(size=10)),
        yaxis=dict(color="#555", gridcolor="#252840",
                   title="Value (norm.)", title_font=dict(size=10)),
        legend=dict(font=dict(color="#888", size=10),
                    orientation="h", y=1.12, x=0),
    )

    # ── Spike raster ──────────────────────────────────────────────────────────
    NEURON_COLORS = ["#7F77DD","#1D9E75","#BA7517","#D85A30",
                     "#4C9BE8","#E8714C","#9467bd","#8c564b"]
    raster_fig = go.Figure()
    for ni in range(8):
        spike_times = [t for t in ts if spk_tr[t, ni] > 0.5]
        raster_fig.add_trace(go.Scatter(
            x=spike_times,
            y=[ni + 1] * len(spike_times),
            mode="markers",
            marker=dict(symbol="line-ns", size=10,
                        color=NEURON_COLORS[ni],
                        line=dict(width=1.5, color=NEURON_COLORS[ni])),
            name=f"N{ni+1}",
            showlegend=False,
        ))

    raster_fig.update_layout(
        paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
        margin=dict(l=40, r=10, t=10, b=30), height=180,
        xaxis=dict(color="#555", gridcolor="#252840",
                   title="Timestep", title_font=dict(size=10)),
        yaxis=dict(color="#555", gridcolor="#252840", tickvals=list(range(1, 9)),
                   ticktext=[f"N{i}" for i in range(1, 9)],
                   title="Neuron", title_font=dict(size=10)),
    )

    # ── Membrane potential ────────────────────────────────────────────────────
    mem_fig = go.Figure()
    for ni in range(8):
        mem_fig.add_trace(go.Scatter(
            x=ts, y=mem_tr[:, ni].tolist(), mode="lines",
            line=dict(color=NEURON_COLORS[ni], width=1),
            name=f"N{ni+1}", showlegend=False, opacity=0.8,
        ))
    mem_fig.add_hline(y=0, line_dash="dot",
                      line_color="#444", line_width=1)

    mem_fig.update_layout(
        paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
        margin=dict(l=40, r=10, t=10, b=30), height=180,
        xaxis=dict(color="#555", gridcolor="#252840",
                   title="Timestep", title_font=dict(size=10)),
        yaxis=dict(color="#555", gridcolor="#252840",
                   title="Membrane V", title_font=dict(size=10)),
    )

    # ── Status text ───────────────────────────────────────────────────────────
    state_str   = "Running" if running else ("Complete" if w >= n_windows else "Paused")
    correct_str = ""
    if w > 0:
        n_correct = sum(p == t for p, t in zip(win_preds[:w], win_truth[:w]))
        correct_str = f"  ·  Accuracy so far: {n_correct}/{w} ({n_correct/w:.0%})"
    status = (f"Window {w}/{n_windows}  ·  {state_str}"
              f"  ·  Spike rate L1: {sr1:.1%}{correct_str}"
              f"  ·  Ground truth: {'Attack' if truth else 'Normal'}"
              f"  ·  Prediction: {'Attack ⚠' if pred else 'Normal ✓'}")

    return (gauge_fig, hist_fig, feat_fig,
            raster_fig, mem_fig, alert_style, status)


if __name__ == "__main__":
    print("Starting FedSpike demo dashboard...")
    print("Open http://127.0.0.1:8050 in your browser\n")
    app.run(debug=False, port=8050)
