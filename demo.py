"""
SpikeGuard — Live Demo Dashboard (v3)
  pip install dash
  python demo.py  →  http://127.0.0.1:8050
"""

import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objects as go
from torch.utils.data import TensorDataset

# ── Config ────────────────────────────────────────────────────────────────────
N_FEATURES  = 4
HIDDEN_SIZE = 64
BETA        = 0.9
WINDOW_SIZE = 50
SEED        = 42
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15
FEAT_NAMES  = ["Entropy", "Max Conf", "Cos Sim", "KL Div"]
INTERVAL_MS = 120 * WINDOW_SIZE

BG     = "#07090f"
BG2    = "#0d1020"
BG3    = "#121628"
BORDER = "#1e2440"
PURPLE = "#8b7ff5"
TEAL   = "#2dd4bf"
CORAL  = "#f97058"
AMBER  = "#f5a623"
MUTED  = "#4a5278"
TEXT   = "#c8cde8"
TEXT2  = "#6b7299"

# ── Data ──────────────────────────────────────────────────────────────────────
print("Loading data...")
X_all   = np.load("data/X.npy")
y_all   = np.load("data/y.npy")
full_ds = TensorDataset(torch.from_numpy(X_all), torch.from_numpy(y_all))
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

demo_seq    = np.load("data/demo_sequence.npy").astype(np.float32)
demo_labels = np.load("data/demo_labels.npy")

# ── Model ─────────────────────────────────────────────────────────────────────
class AttackDetectorSNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1  = nn.Linear(N_FEATURES,      HIDDEN_SIZE)
        self.fc2  = nn.Linear(HIDDEN_SIZE * 2, HIDDEN_SIZE // 2)
        self.fc3  = nn.Linear(HIDDEN_SIZE,     2)
        self.lif1 = snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True)
        self.lif2 = snn.Leaky(beta=BETA, learn_beta=True, learn_threshold=True)

    def forward(self, x, return_spikes=False):
        T    = x.size(1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        out  = torch.zeros(1, 2)
        sc1  = sc2 = 0.0
        spk_tr = []
        mem_tr = []
        for t in range(T):
            xt         = x[:, t, :]
            cur1       = self.fc1(xt)
            spk1, mem1 = self.lif1(cur1, mem1)
            c1         = torch.cat([spk1, cur1], dim=-1)
            cur2       = self.fc2(c1)
            spk2, mem2 = self.lif2(cur2, mem2)
            c2         = torch.cat([spk2, cur2], dim=-1)
            out       += self.fc3(c2)
            sc1       += spk1.mean().item()
            sc2       += spk2.mean().item()
            if return_spikes:
                spk_tr.append(spk1[0, :12].detach().numpy())
                mem_tr.append(mem1[0, :12].detach().numpy())
        sr = [sc1 / T, sc2 / T]
        if return_spikes:
            return out, sr, np.stack(spk_tr), np.stack(mem_tr)
        return out, sr

model = AttackDetectorSNN()
model.load_state_dict(torch.load("checkpoints/snn_best.pt", map_location="cpu"))
model.eval()

# ── Precompute ────────────────────────────────────────────────────────────────
n_windows  = len(demo_seq) // WINDOW_SIZE
win_scores, win_preds, win_truth = [], [], []
win_spikes, win_mem, win_sr      = [], [], []

for w in range(n_windows):
    seg   = demo_seq[w * WINDOW_SIZE:(w+1) * WINDOW_SIZE]
    x_t   = normalise(torch.from_numpy(seg).unsqueeze(0))
    with torch.no_grad():
        logits, sr, spk_tr, mem_tr = model(x_t, return_spikes=True)
    probs = torch.softmax(logits, dim=-1)[0]
    win_scores.append(float(probs[1]))
    win_preds.append(int(logits.argmax()))
    win_truth.append(int(demo_labels[w * WINDOW_SIZE]))
    win_spikes.append(spk_tr)
    win_mem.append(mem_tr)
    win_sr.append(sr[0])

print(f"Ready — {n_windows} windows precomputed.\n")

# ── Plotly helpers ────────────────────────────────────────────────────────────
BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="'DM Mono',monospace", color=TEXT2, size=10),
    margin=dict(l=36, r=8, t=6, b=28),
    autosize=True,
    uirevision="lock",
)

def ax(title=""):
    return dict(color=MUTED, gridcolor=BORDER, gridwidth=0.5,
                zeroline=False, title=title,
                title_font=dict(size=9, color=MUTED),
                tickfont=dict(size=9))

def empty():
    f = go.Figure()
    f.update_layout(**BASE, xaxis=ax(), yaxis=ax())
    return f

NCOLS = ["#8b7ff5","#2dd4bf","#f97058","#f5a623",
         "#60a5fa","#f472b6","#34d399","#fb923c",
         "#a78bfa","#38bdf8","#fbbf24","#f87171"]

# ── CSS ───────────────────────────────────────────────────────────────────────
CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@600;700;800&display=swap');
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}

html,body{{height:100%;overflow:hidden;background:{BG};color:{TEXT};font-family:'DM Mono',monospace}}

/* make Dash root fill full height */
#react-entry-point,#react-entry-point>div{{height:100%;display:flex;flex-direction:column}}

body::before{{content:'';position:fixed;inset:0;
  background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,.03) 2px,rgba(0,0,0,.03) 4px);
  pointer-events:none;z-index:9999}}

/* ── header ── */
.hdr{{flex-shrink:0;display:flex;align-items:center;justify-content:space-between;
  padding:10px 24px;border-bottom:1px solid {BORDER};background:{BG2}}}
.logo{{font-family:'Syne',sans-serif;font-weight:800;font-size:20px;letter-spacing:-.5px;color:#fff}}
.logo span{{color:{PURPLE}}}
.tagline{{font-size:9px;color:{TEXT2};letter-spacing:.1em;text-transform:uppercase;margin-top:2px}}
.ctrls{{display:flex;gap:8px;align-items:center}}

/* ── running pill ── */
.pill{{display:flex;align-items:center;gap:7px;font-size:10px;letter-spacing:.1em;
  text-transform:uppercase;padding:5px 13px;border-radius:20px;border:1px solid {BORDER};
  color:{TEXT2};transition:all .3s}}
.pill.on{{color:{TEAL};border-color:{TEAL}66;background:{TEAL}12;
  animation:pill-glow 2s ease-in-out infinite}}
.pill::before{{content:'';display:inline-block;width:7px;height:7px;border-radius:50%;background:{MUTED};transition:all .3s}}
.pill.on::before{{background:{TEAL};animation:dot-blink 1s ease-in-out infinite}}
@keyframes dot-blink{{0%,100%{{opacity:1;box-shadow:0 0 6px {TEAL}}}50%{{opacity:.25;box-shadow:none}}}}
@keyframes pill-glow{{0%,100%{{box-shadow:0 0 0 0 {TEAL}00}}50%{{box-shadow:0 0 14px 3px {TEAL}33}}}}

/* ── buttons ── */
.btn{{background:{BG3};border:1px solid {BORDER};color:{TEXT};font-family:'DM Mono',monospace;
  font-size:11px;padding:7px 14px;border-radius:6px;cursor:pointer;letter-spacing:.05em;transition:all .15s}}
.btn:hover{{border-color:{PURPLE};color:{PURPLE}}}
.btn-p{{background:{PURPLE}22;border-color:{PURPLE};color:{PURPLE}}}
.btn-p:hover{{background:{PURPLE}44}}
.btn-live{{background:{TEAL}18;border-color:{TEAL};color:{TEAL};
  animation:btn-pulse 1.5s ease-in-out infinite}}
@keyframes btn-pulse{{0%,100%{{box-shadow:0 0 0 0 {TEAL}00}}50%{{box-shadow:0 0 10px 2px {TEAL}44}}}}

/* ── main grid — fills remaining height ── */
.grid{{flex:1;min-height:0;display:grid;
  grid-template-columns:220px 1fr 1fr;
  grid-template-rows:1fr 1fr;
  gap:1px;background:{BORDER};border-top:1px solid {BORDER}}}

/* ── panels ── */
.panel{{background:{BG2};padding:10px 12px;display:flex;flex-direction:column;min-height:0;overflow:hidden}}
.plbl{{flex-shrink:0;font-size:9px;letter-spacing:.12em;text-transform:uppercase;
  color:{TEXT2};margin-bottom:6px;display:flex;align-items:center;gap:6px}}
.plbl::before{{content:'';display:inline-block;width:4px;height:4px;border-radius:50%;background:{PURPLE}}}

/* score panel */
.score{{flex-shrink:0;font-family:'Syne',sans-serif;font-size:52px;font-weight:800;
  line-height:1;text-align:center;margin:4px 0;transition:color .4s}}
.slbl{{flex-shrink:0;text-align:center;font-size:9px;letter-spacing:.15em;text-transform:uppercase;color:{TEXT2};margin-bottom:6px}}
.verdict{{flex-shrink:0;font-family:'Syne',sans-serif;font-size:11px;font-weight:700;
  letter-spacing:.2em;text-transform:uppercase;padding:5px 12px;border-radius:4px;
  text-align:center;display:block;margin-top:8px;transition:all .3s}}
.ptrack{{flex-shrink:0;height:4px;background:{BORDER};border-radius:2px;margin:8px 0 4px;overflow:hidden}}
.pfill{{height:100%;border-radius:2px;transition:width .3s ease,background .4s}}
.wins{{display:flex;flex-wrap:wrap;gap:3px;margin-top:6px}}
.wd{{width:7px;height:7px;border-radius:2px;background:{BORDER}}}
.wd.n{{background:{TEAL}}}
.wd.a{{background:{CORAL}}}
.wd.m{{background:{AMBER};opacity:.8}}
.wd.cur{{outline:2px solid #fff;outline-offset:1px}}

/* alert */
.alert-off{{display:none}}
.alert-on{{position:fixed;top:0;left:0;right:0;z-index:1000;
  background:linear-gradient(90deg,#1a0000,{CORAL}33,#1a0000);
  border-bottom:1px solid {CORAL};padding:9px;text-align:center;
  font-family:'Syne',sans-serif;font-size:13px;font-weight:700;
  color:{CORAL};letter-spacing:.15em;text-transform:uppercase;
  animation:pa 1s ease-in-out infinite}}
@keyframes pa{{0%,100%{{opacity:1}}50%{{opacity:.55}}}}

/* status */
.sbar{{flex-shrink:0;background:{BG3};border-top:1px solid {BORDER};padding:6px 24px;
  display:flex;gap:20px;font-size:9px;color:{TEXT2};letter-spacing:.06em}}
.sbar b{{color:{TEXT}}}

/* keep Plotly graphs visible during callback updates (suppress Dash loading fade) */
[data-dash-is-loading="true"]{{visibility:visible!important;opacity:1!important}}
.dash-graph .js-plotly-plot,.dash-graph .plot-container{{opacity:1!important}}
"""

# ── App ───────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.index_string = f"""<!DOCTYPE html>
<html style="height:100%">
<head>
  {{%metas%}}<title>SpikeGuard</title>{{%favicon%}}{{%css%}}
  <style>{CSS}</style>
</head>
<body>{{%app_entry%}}<footer>{{%config%}}{{%scripts%}}{{%renderer%}}</footer></body>
</html>"""

GCF = dict(displayModeBar=False, responsive=True)

app.layout = html.Div(style={"display":"flex","flexDirection":"column","height":"100vh"}, children=[

    # Alert
    html.Div(id="alert", className="alert-off",
             children="⚠  ATTACK DETECTED — MODEL EXTRACTION IN PROGRESS  ⚠"),

    # Header
    html.Div(className="hdr", children=[
        html.Div([
            html.Div(["Spike", html.Span("Guard")], className="logo"),
            html.Div("SNN · Gateway · Real-time threat detection", className="tagline"),
        ]),
        html.Div(className="ctrls", children=[
            html.Div(id="pill", className="pill", children="Idle"),
            html.Button("▶  Run",   id="btn-play",  className="btn btn-p"),
            html.Button("⏸  Pause", id="btn-pause", className="btn"),
            html.Button("↺  Reset", id="btn-reset", className="btn"),
        ]),
    ]),

    # Grid
    html.Div(className="grid", children=[

        # Col 1 — score panel (spans both rows)
        html.Div(className="panel",
                 style={"gridRow":"1/3","gridColumn":"1","overflowY":"auto"}, children=[
            html.Div("Suspicion score", className="plbl"),
            html.Div(id="score", className="score", style={"color":TEAL}, children="0%"),
            html.Div("attack probability", className="slbl"),
            html.Div(className="ptrack", children=[
                html.Div(id="pbar", className="pfill",
                         style={"width":"0%","background":TEAL}),
            ]),
            html.Div(id="verdict", className="verdict",
                     style={"background":f"{TEAL}22","color":TEAL,
                            "border":f"1px solid {TEAL}44"}, children="NORMAL"),

            html.Div(style={"marginTop":"14px"}, children=[
                html.Div("Spike rate L1", className="plbl"),
                html.Div(className="ptrack", children=[
                    html.Div(id="srbar", className="pfill",
                             style={"width":"0%","background":PURPLE}),
                ]),
                html.Div(id="srlbl", style={"fontSize":"9px","color":TEXT2,"marginTop":"3px"},
                         children="0%"),
            ]),

            html.Div(style={"marginTop":"14px"}, children=[
                html.Div("Window log", className="plbl"),
                html.Div(id="wins", className="wins"),
            ]),
        ]),

        # Row 1 Col 2 — history
        html.Div(className="panel", style={"gridRow":"1","gridColumn":"2"}, children=[
            html.Div("Attack probability — window history", className="plbl"),
            dcc.Graph(id="gchart", config=GCF, figure=empty(),
                      style={"flex":"1","minHeight":"0"}),
        ]),

        # Row 1 Col 3 — features
        html.Div(className="panel", style={"gridRow":"1","gridColumn":"3"}, children=[
            html.Div("Incoming query features — current window", className="plbl"),
            dcc.Graph(id="gfeat", config=GCF, figure=empty(),
                      style={"flex":"1","minHeight":"0"}),
        ]),

        # Row 2 Col 2 — raster
        html.Div(className="panel", style={"gridRow":"2","gridColumn":"2"}, children=[
            html.Div("SNN layer 1 — spike raster (12 neurons × 50 timesteps)", className="plbl"),
            dcc.Graph(id="graster", config=GCF, figure=empty(),
                      style={"flex":"1","minHeight":"0"}),
        ]),

        # Row 2 Col 3 — membrane
        html.Div(className="panel", style={"gridRow":"2","gridColumn":"3"}, children=[
            html.Div("Membrane potential — evidence accumulation over window", className="plbl"),
            dcc.Graph(id="gmem", config=GCF, figure=empty(),
                      style={"flex":"1","minHeight":"0"}),
        ]),
    ]),

    # Status bar
    html.Div(className="sbar", children=[
        html.Div(["Window ", html.B(id="sw")]),
        html.Div(["Truth ",  html.B(id="st")]),
        html.Div(["Pred ",   html.B(id="sp")]),
        html.Div(["Acc ",    html.B(id="sa")]),
        html.Div(["State ",  html.B(id="ss")]),
    ]),

    dcc.Store(id="store", data={"w":0,"running":False,"scores":[],"truths":[]}),
    dcc.Interval(id="iv", interval=INTERVAL_MS, disabled=True),
])

# ── State callback ─────────────────────────────────────────────────────────────
@app.callback(
    Output("store","data"), Output("iv","disabled"),
    Input("btn-play","n_clicks"), Input("btn-pause","n_clicks"),
    Input("btn-reset","n_clicks"), Input("iv","n_intervals"),
    State("store","data"), prevent_initial_call=True,
)
def tick(play, pause, reset, _, s):
    t = dash.callback_context.triggered[0]["prop_id"]
    if "btn-play"  in t: s["running"]=True;  return s, False
    if "btn-pause" in t: s["running"]=False; return s, True
    if "btn-reset" in t: return {"w":0,"running":False,"scores":[],"truths":[]}, True
    if "iv" in t and s["running"]:
        w = s["w"]
        if w < n_windows:
            s["scores"].append(win_scores[w])
            s["truths"].append(win_truth[w])
            s["w"] = w + 1
        else:
            s["running"] = False; return s, True
    return s, not s["running"]


# ── UI callback ────────────────────────────────────────────────────────────────
@app.callback(
    Output("score","children"),   Output("score","style"),
    Output("pbar","style"),       Output("verdict","children"),
    Output("verdict","style"),    Output("srbar","style"),
    Output("srlbl","children"),   Output("wins","children"),
    Output("alert","className"),  Output("pill","className"),
    Output("pill","children"),    Output("btn-play","className"),
    Output("gchart","figure"),    Output("gfeat","figure"),
    Output("graster","figure"),   Output("gmem","figure"),
    Output("sw","children"),      Output("st","children"),
    Output("sp","children"),      Output("sa","children"),
    Output("ss","children"),
    Input("store","data"),
)
def redraw(s):
    w      = s["w"]
    scores = s["scores"]
    truths = s["truths"]
    run    = s["running"]
    wi     = max(0, w-1)

    score  = win_scores[wi] if w > 0 else 0.0
    pred   = win_preds[wi]  if w > 0 else 0
    truth  = win_truth[wi]  if w > 0 else 0
    sr1    = win_sr[wi]     if w > 0 else 0.0
    spk_tr = win_spikes[wi] if w > 0 else np.zeros((WINDOW_SIZE,12))
    mem_tr = win_mem[wi]    if w > 0 else np.zeros((WINDOW_SIZE,12))
    feat   = demo_seq[wi*WINDOW_SIZE:(wi+1)*WINDOW_SIZE]
    ts     = list(range(WINDOW_SIZE))

    attack = pred == 1
    pct    = int(score*100)
    col    = CORAL if attack else TEAL

    score_sty   = {"color":col,"fontSize":"52px","fontFamily":"'Syne',sans-serif",
                   "fontWeight":"800","lineHeight":"1","textAlign":"center",
                   "margin":"4px 0","transition":"color .4s"}
    pbar_sty    = {"width":f"{pct}%","background":col,"height":"100%",
                   "borderRadius":"2px","transition":"all .3s"}
    vrd_txt     = "⚠  ATTACK" if attack else "✓  NORMAL"
    vrd_sty     = {"background":f"{col}22","color":col,
                   "fontFamily":"'Syne',sans-serif","fontSize":"11px","fontWeight":"700",
                   "letterSpacing":"0.2em","textTransform":"uppercase","padding":"5px 12px",
                   "borderRadius":"4px","textAlign":"center","display":"block",
                   "marginTop":"8px","border":f"1px solid {col}44","transition":"all .3s"}
    srbar_sty   = {"width":f"{sr1*100:.0f}%","background":PURPLE,
                   "height":"100%","borderRadius":"2px"}
    alert_cls   = "alert-on" if attack else "alert-off"

    # Running pill + button
    pill_cls  = "pill on" if run else "pill"
    pill_txt  = "● Running" if run else "● Idle"
    btn_cls   = "btn btn-live" if run else "btn btn-p"

    # Window dots
    dots = []
    for i in range(n_windows):
        if i >= w:               cls = "wd"
        elif win_preds[i] == win_truth[i]:
            cls = f"wd {'a' if win_truth[i] else 'n'}"
        else:                    cls = "wd m"
        if i == wi and w > 0:   cls += " cur"
        dots.append(html.Div(className=cls, title=f"W{i+1}"))

    # ── History ───────────────────────────────────────────────────────────────
    hf = go.Figure()
    if scores:
        xs = list(range(len(scores)))
        for i,t in enumerate(truths):
            if t: hf.add_vrect(x0=i-.5,x1=i+.5,fillcolor=CORAL,opacity=.094,
                               layer="below",line_width=0)
        hf.add_trace(go.Scatter(x=xs,y=scores,mode="lines",
                                line=dict(color=PURPLE,width=1.5),
                                fill="tozeroy",fillcolor="rgba(139,127,245,0.125)"))
        hf.add_hline(y=.5,line_dash="dash",line_color=CORAL,
                     line_width=.8,opacity=.5)
    hf.update_layout(**BASE,xaxis=ax("window #"),
                     yaxis=ax("score"),yaxis_range=[0,1],
                     xaxis_range=[-0.5, n_windows-0.5])

    # ── Features ──────────────────────────────────────────────────────────────
    ff = go.Figure()
    FC = [PURPLE,TEAL,AMBER,CORAL]
    for fi,(nm,fc) in enumerate(zip(FEAT_NAMES,FC)):
        v  = feat[:,fi].tolist()
        mn,mx = min(v),max(v)
        nv = [(x-mn)/(mx-mn+1e-8) for x in v]
        ff.add_trace(go.Scatter(x=ts,y=nv,mode="lines",name=nm,
                                line=dict(color=fc,width=1.2),opacity=.9))
    ff.update_layout(**BASE,xaxis=ax("query #"),yaxis=ax("norm."),
                     legend=dict(font=dict(size=9,color=TEXT2),
                                 orientation="h",y=1.15,x=0,
                                 bgcolor="rgba(0,0,0,0)",borderwidth=0))

    # ── Raster ────────────────────────────────────────────────────────────────
    rf = go.Figure()
    for ni in range(12):
        st = [t for t in ts if spk_tr[t,ni]>.5]
        if st:
            rf.add_trace(go.Scatter(
                x=st,y=[ni+1]*len(st),mode="markers",
                marker=dict(symbol="line-ns",size=10,color=NCOLS[ni],
                            line=dict(width=1.5,color=NCOLS[ni])),
                showlegend=False))
    rf.update_layout(**BASE,xaxis=ax("timestep"),
                     yaxis=dict(color=MUTED,gridcolor=BORDER,gridwidth=.5,
                                tickvals=list(range(1,13)),
                                ticktext=[f"N{i}" for i in range(1,13)],
                                title="neuron",title_font=dict(size=9,color=MUTED),
                                tickfont=dict(size=8),zeroline=False))

    # ── Membrane ──────────────────────────────────────────────────────────────
    mf = go.Figure()
    for ni in range(12):
        mf.add_trace(go.Scatter(x=ts,y=mem_tr[:,ni].tolist(),mode="lines",
                                line=dict(color=NCOLS[ni],width=.9),
                                opacity=.75,showlegend=False))
    mf.add_hline(y=0,line_color=BORDER,line_width=.5)
    mf.update_layout(**BASE,xaxis=ax("timestep"),yaxis=ax("membrane V"))

    # ── Status ────────────────────────────────────────────────────────────────
    state_s = "running" if run else ("done" if w>=n_windows else "paused")
    acc_s   = "—"
    if w > 0:
        nc    = sum(p==t for p,t in zip(win_preds[:w],win_truth[:w]))
        acc_s = f"{nc}/{w} ({nc/w:.0%})"

    return (
        f"{pct}%", score_sty, pbar_sty,
        vrd_txt,   vrd_sty,
        srbar_sty, f"{sr1:.1%}",
        dots,      alert_cls,
        pill_cls,  pill_txt,  btn_cls,
        hf, ff, rf, mf,
        f"{w}/{n_windows}",
        "Attack" if truth else "Normal",
        "Attack ⚠" if pred else "Normal ✓",
        acc_s, state_s,
    )


if __name__ == "__main__":
    print("Open http://127.0.0.1:8050\n")
    app.run(debug=False, port=8050)