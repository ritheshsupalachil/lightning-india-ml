"""
ML PIPELINE v6 — KAN EXTENSION
================================
Adds two KAN-based models to the existing v5 baseline:

  Stage 3b — Standalone KAN on 44 features
             KAN([44, 64, 1]) trained on balanced subsample.
             Key benefit: learnable spline activations are
             visualisable — shows the functional form of the
             totalx/q700/CAPE → P(lightning) relationships.

  Stage 4b — BiLSTM-KAN (KAN classification head)
             Same BiLSTM encoder as v5 but MLP head replaced
             by KAN([hidden*2, 32, 1]). Follows Chen et al. 2026
             already cited in §8.

File naming — all KAN outputs use _kan_ suffix:
  models/kan_v5.pt                  standalone KAN checkpoint
  models/bilstm_kan_v5.pt           BiLSTM-KAN checkpoint
  models/result_kan_v5.json         standalone KAN test metrics
  models/result_bilstm_kan_v5.json  BiLSTM-KAN test metrics
  models/kan_v5_prob_te.npy         standalone KAN test probs
  models/bilstm_kan_v5_prob_te.npy  BiLSTM-KAN test probs
  figures/fig_kan_activations.pdf   spline activation plots
  figures/fig_kan_comparison.pdf    6-model comparison

Prerequisites (already exist from ml_pipeline_v5.py):
  models/scaler_v5.pkl
  models/feature_medians_v5.pkl
  models/arrays_v5/                 (reused by BiLSTM-KAN)
  data/fused/ml_{train,val,test}.parquet

Usage:
  python ml_pipeline_v6_kan.py              # both stages
  python ml_pipeline_v6_kan.py --only kan   # standalone only
  python ml_pipeline_v6_kan.py --only bilstm_kan

Submit via SLURM:
  sbatch run_ml_kan.slurm
"""

import warnings, json, gc, argparse
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             confusion_matrix, classification_report)
import joblib

warnings.filterwarnings("ignore")

import builtins
_orig_print = builtins.print
def print(*args, **kwargs):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    kwargs.setdefault("flush", True)
    _orig_print(f"[{ts}]", *args, **kwargs)

# ── KAN implementation (self-contained, no pip install required) ──────────
# kan_layer.py must be in the same directory as this script.
try:
    from kan_layer import KAN as EfficientKAN
    KAN_AVAILABLE = True
    print("KAN: loaded from kan_layer.py (self-contained implementation)")
except ImportError:
    KAN_AVAILABLE = False
    print("WARNING: kan_layer.py not found in current directory.")
    print("  Copy kan_layer.py to PAPER1_CODING/ and retry.")


# ── paths ─────────────────────────────────────────────────────────────────
PAPER_DIR = Path("/home/rithesh/RESEARCH/PAPER/PAPER1_CODING")
FUSED_DIR = PAPER_DIR / "data" / "fused"
MODEL_DIR = PAPER_DIR / "models"
FIG_DIR   = PAPER_DIR / "figures"
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

# ── feature columns ───────────────────────────────────────────────────────
PRESSURE_COLS = [
    "t_1000hPa","t_925hPa","t_850hPa","t_700hPa","t_500hPa",
    "t_300hPa","t_200hPa",
    "q_1000hPa","q_925hPa","q_850hPa","q_700hPa","q_500hPa",
    "r_1000hPa","r_925hPa","r_850hPa","r_700hPa","r_500hPa",
    "u_1000hPa","u_925hPa","u_850hPa","u_700hPa","u_200hPa",
    "v_1000hPa","v_925hPa","v_850hPa","v_700hPa","v_200hPa",
    "z_1000hPa","z_850hPa","z_500hPa","z_200hPa",
    "delta_t_850_500","q_wind_850","bulk_shear_850_200",
]
SINGLE_COLS  = ["cape","cin","kx","totalx","blh","vimd","t2m","d2m","msl","sp"]
FEATURE_COLS = PRESSURE_COLS + SINGLE_COLS
TARGET_COL   = "lightning"
assert len(FEATURE_COLS) == 44


# ── metrics (same as v5) ──────────────────────────────────────────────────
def compute_metrics(y_true, y_prob, thr=None, n_boot=500, seed=42):
    if thr is None:
        best_tss = best_thr = 0.
        for t in np.percentile(y_prob, np.linspace(80, 99.9, 200)):
            pred        = (y_prob >= t).astype(int)
            tn,fp,fn,tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
            tss = tp/max(tp+fn,1) - fp/max(fp+tn,1)
            if tss > best_tss: best_tss,best_thr = tss,t
        thr = best_thr

    auc_roc = roc_auc_score(y_true, y_prob)
    auc_pr  = average_precision_score(y_true, y_prob)
    pred        = (y_prob >= thr).astype(int)
    tn,fp,fn,tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
    n   = len(y_true)
    pod = tp/max(tp+fn,1); pofd=fp/max(fp+tn,1)
    tss = pod-pofd; far=fp/max(fp+tp,1)
    yyr = (tp+fp)*(tp+fn)/max(n,1)
    ets = (tp-yyr)/max(tp+fp+fn-yyr,1)
    hss = 2*(tp*tn-fp*fn)/max((tp+fn)*(fn+tn)+(tp+fp)*(fp+tn),1)

    m = dict(auc_roc=float(auc_roc), auc_pr=float(auc_pr),
             tss=float(tss), ets=float(ets), hss=float(hss),
             pod=float(pod), far=float(far), thr=float(thr),
             tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))

    rng  = np.random.default_rng(seed)
    tsss = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=min(n, 1_000_000))  # subsample for speed
        yt,yp = y_true[idx], y_prob[idx]
        if yt.sum()==0 or yt.sum()==len(yt): continue
        pr = (yp>=thr).astype(int)
        tn_b,fp_b,fn_b,tp_b = confusion_matrix(yt,pr,labels=[0,1]).ravel()
        tsss.append(tp_b/max(tp_b+fn_b,1) - fp_b/max(fp_b+tn_b,1))
    if tsss:
        lo,hi = np.percentile(tsss,[2.5,97.5])
        m["tss_ci_lo"] = float(lo); m["tss_ci_hi"] = float(hi)
    return m


def print_metrics(name, m):
    ci = (f" [{m['tss_ci_lo']:.4f},{m['tss_ci_hi']:.4f}]"
          if "tss_ci_lo" in m else "")
    print(f"\n  ══ {name} ══")
    print(f"  AUC-ROC : {m['auc_roc']:.4f}")
    print(f"  AUC-PR  : {m['auc_pr']:.6f}")
    print(f"  TSS     : {m['tss']:.4f}{ci}")
    print(f"  ETS     : {m['ets']:.4f}")
    print(f"  POD     : {m['pod']:.4f}  FAR: {m['far']:.4f}")
    print(f"  Thr     : {m['thr']:.4f}")
    print(f"  TP={m['tp']:,} FP={m['fp']:,} FN={m['fn']:,} TN={m['tn']:,}")


# ── data helpers ──────────────────────────────────────────────────────────
def load_flat(split):
    """Load ML split, impute CIN NaN with median, scale."""
    df      = pd.read_parquet(FUSED_DIR / f"ml_{split}.parquet")
    medians = joblib.load(MODEL_DIR / "feature_medians_v5.pkl")
    scaler  = joblib.load(MODEL_DIR / "scaler_v5.pkl")
    avail   = [c for c in FEATURE_COLS if c in df.columns]
    X = df[avail].fillna(medians[avail]).values.astype(np.float32)
    X = scaler.transform(X)
    y = df[TARGET_COL].values.astype(int)
    return X, y


def balanced_idx(y, neg_ratio=20, seed=42):
    pos   = np.where(y==1)[0]; neg = np.where(y==0)[0]
    n_neg = min(len(neg), len(pos)*neg_ratio)
    pos_s = np.tile(pos, neg_ratio+1)[:n_neg//neg_ratio + len(pos)]
    np.random.seed(seed)
    neg_s = np.random.choice(neg, n_neg, replace=False)
    idx   = np.concatenate([pos_s, neg_s])
    np.random.shuffle(idx)
    return idx


class FlatDS(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(np.ascontiguousarray(X), dtype=torch.float32)
        self.y = torch.tensor(y.astype(np.float32), dtype=torch.float32)
    def __len__(self):        return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.):
        super().__init__(); self.a=alpha; self.g=gamma
    def forward(self, logit, tgt):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logit, tgt, reduction="none")
        pt  = torch.sigmoid(logit)*tgt + (1-torch.sigmoid(logit))*(1-tgt)
        return (self.a*(1-pt)**self.g*bce).mean()


# ════════════════════════════════════════════════════════════════════
#  STAGE 3b — STANDALONE KAN
# ════════════════════════════════════════════════════════════════════

def stage_kan():
    if not KAN_AVAILABLE:
        raise SystemExit("Install efficient-kan:  pip install efficient-kan")

    print(f"\n{'='*60}")
    print("STAGE 3b — STANDALONE KAN  (KAN([44, 64, 1]))")
    print(f"{'='*60}")

    ckpt_fp   = MODEL_DIR / "kan_v5.pt"
    result_fp = MODEL_DIR / "result_kan_v5.json"

    if result_fp.exists() and ckpt_fp.exists():
        print("  Result file exists — skipping "
              "(delete result_kan_v5.json to rerun)")
        return json.loads(result_fp.read_text())

    # ── data ────────────────────────────────────────────────────────
    print("  Loading data ...")
    X_tr, y_tr = load_flat("train")
    X_va, y_va = load_flat("val")
    X_te, y_te = load_flat("test")
    print(f"  Train: {len(y_tr):,}  Val: {len(y_va):,}  Test: {len(y_te):,}")

    tr_idx = balanced_idx(y_tr, neg_ratio=20)
    ds_tr  = FlatDS(X_tr, y_tr)
    ds_va  = FlatDS(X_va, y_va)
    ds_te  = FlatDS(X_te, y_te)

    dl_tr = DataLoader(ds_tr, 2048, sampler=SubsetRandomSampler(tr_idx),
                       num_workers=4, pin_memory=True, persistent_workers=True)
    dl_va = DataLoader(ds_va, 4096, shuffle=False,
                       num_workers=4, pin_memory=True, persistent_workers=True)
    dl_te = DataLoader(ds_te, 4096, shuffle=False,
                       num_workers=4, pin_memory=True, persistent_workers=True)

    # ── model ────────────────────────────────────────────────────────
    # KAN architecture: 44 → 64 → 1
    # grid_size=5, spline_order=3 (cubic B-splines, 8 basis functions)
    # grid_range=[-4, 4] covers >99.99% of standardised inputs
    model = EfficientKAN(
        layers_hidden=[44, 64, 1],
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        grid_range=[-4., 4.],
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  KAN params: {n_params:,}")
    print(f"  Architecture: KAN([44, 64, 1])  "
          f"grid_size=5  spline_order=3")
    print(f"  Sampler: {len(tr_idx):,} samples/epoch  ({len(dl_tr)} batches)")

    EPOCHS   = 30
    PATIENCE = 8
    LR       = 1e-3
    crit     = FocalLoss(0.75, 2.0)
    opt      = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-4)
    sched    = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=EPOCHS, eta_min=LR*0.01)

    # Grid update from training sample (important for KAN)
    print("  Updating KAN grid from training sample ...")
    sample_X = torch.tensor(
        X_tr[tr_idx[:min(len(tr_idx), 50_000)]], dtype=torch.float32
    ).to(DEVICE)
    model.update_grid_from_samples(sample_X)
    del sample_X; gc.collect()
    print("  Grid updated.")

    best_aucpr = 0.; best_thr = 0.5; pat = 0; hist = []
    print(f"\n  {'Ep':>3}  {'Loss':>8}  {'AUC-ROC':>8}  {'AUC-PR':>10}  "
          f"{'TSS':>7}  {'LR':>9}")
    print("  " + "-"*58)

    for ep in range(1, EPOCHS+1):
        model.train()
        tloss = nb = 0
        for Xb, yb in dl_tr:
            Xb = Xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out  = model(Xb).squeeze(-1)
            loss = crit(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tloss += loss.item(); nb += 1
        sched.step()

        model.eval()
        probs = []
        with torch.no_grad():
            for Xb,_ in dl_va:
                probs.append(
                    torch.sigmoid(model(Xb.to(DEVICE)).squeeze(-1)).cpu().numpy())
        probs_va = np.concatenate(probs)
        m = compute_metrics(y_va, probs_va, n_boot=0)
        print(f"  {ep:3d}  {tloss/nb:8.5f}  {m['auc_roc']:8.4f}  "
              f"{m['auc_pr']:10.6f}  {m['tss']:7.4f}  "
              f"{opt.param_groups[0]['lr']:9.2e}")
        hist.append({"ep":ep, **m})

        if m["auc_pr"] > best_aucpr:
            best_aucpr=m["auc_pr"]; best_thr=m["thr"]; pat=0
            torch.save({"ep":ep,"state":model.state_dict(),
                        "thr":best_thr,"metrics":m}, ckpt_fp)
        else:
            pat += 1
            if pat >= PATIENCE:
                print(f"\n  Early stop ep={ep}  best AUC-PR={best_aucpr:.6f}")
                break

    pd.DataFrame(hist).to_csv(MODEL_DIR/"kan_v5_history.csv", index=False)

    # ── test evaluation ──────────────────────────────────────────────
    ckpt = torch.load(ckpt_fp, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state"])
    model.eval()

    probs_te = []
    with torch.no_grad():
        for Xb,_ in dl_te:
            probs_te.append(
                torch.sigmoid(model(Xb.to(DEVICE)).squeeze(-1)).cpu().numpy())
    prob_te = np.concatenate(probs_te)

    m_te = compute_metrics(y_te, prob_te, thr=best_thr, n_boot=500)
    print_metrics("Standalone KAN — Test Set", m_te)
    print(classification_report(y_te, (prob_te>=best_thr).astype(int),
                                target_names=["no-lt","lt"], digits=4))

    np.save(MODEL_DIR/"kan_v5_prob_te.npy", prob_te.astype(np.float32))
    np.save(MODEL_DIR/"kan_v5_y_te.npy",    y_te.astype(np.int8))

    result = {"test":m_te, "best_epoch":int(ckpt["ep"]), "val_thr":best_thr}
    with open(result_fp,"w") as f: json.dump(result, f, indent=2, default=str)
    print(f"  Saved → result_kan_v5.json")

    # Generate KAN activation plots
    _kan_activation_plots(model, y_te, X_te)

    return result


def _kan_activation_plots(model, y_te, X_te):
    """
    PDP-style KAN activation plots: sweep each top-5 feature across its
    range while holding others at zero (normalised median ≈ 0).
    Shows the functional form learned by KAN for each feature.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scaler  = joblib.load(MODEL_DIR/"scaler_v5.pkl")
        imp_fp  = MODEL_DIR/"xgb_v5_importance.csv"
        if not imp_fp.exists():
            print("  Skipping activation plots (xgb importance not found)")
            return

        imp = pd.read_csv(imp_fp, index_col=0).iloc[:,0]
        top5 = imp.nlargest(5).index.tolist()

        fig, axes = plt.subplots(1, 5, figsize=(9.0, 2.0), sharey=False)
        model.eval()

        for ax, feat in zip(axes, top5):
            j     = FEATURE_COLS.index(feat)
            # Sweep in normalised space [-3.5, 3.5]
            x_norm = np.linspace(-3.5, 3.5, 150).astype(np.float32)
            X_sweep = np.zeros((len(x_norm), 44), dtype=np.float32)
            X_sweep[:, j] = x_norm

            with torch.no_grad():
                prob = torch.sigmoid(
                    model(torch.tensor(X_sweep, device=DEVICE)).squeeze(-1)
                ).cpu().numpy()

            # Convert normalised x back to physical units
            x_phys = x_norm * scaler.scale_[j] + scaler.mean_[j]

            ax.plot(x_phys, prob, lw=1.2, color="#1f5fa8")
            ax.set_xlabel(feat.replace("_"," ").replace("hPa"," hPa"),
                          fontsize=6.5)
            ax.set_title(f"Gain={imp[feat]*100:.1f}%", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.spines[["top","right"]].set_visible(False)

        axes[0].set_ylabel("P(lightning)", fontsize=7.5)
        fig.suptitle("KAN learned activation functions — top-5 features",
                     fontsize=8.5)
        fig.tight_layout()
        out = FIG_DIR/"fig_kan_activations.pdf"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Activation plot → {out.name}")
    except Exception as e:
        print(f"  Activation plot error: {e}")


# ════════════════════════════════════════════════════════════════════
#  STAGE 4b — BiLSTM-KAN
# ════════════════════════════════════════════════════════════════════

# Re-use temporal dataset from v5
class TemporalDS(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(np.ascontiguousarray(X), dtype=torch.float32)
        self.y = torch.tensor(y.astype(np.float32), dtype=torch.float32)
    def __len__(self):        return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


class ResidualMLP(nn.Module):
    def __init__(self, in_d, h=256):
        super().__init__()
        self.net  = nn.Sequential(
            nn.Linear(in_d,h), nn.LayerNorm(h), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(h,h), nn.LayerNorm(h))
        self.proj = nn.Linear(in_d,h) if in_d!=h else nn.Identity()
        self.act  = nn.ReLU()
    def forward(self,x): return self.act(self.net(x)+self.proj(x))


class TempAttn(nn.Module):
    def __init__(self,h):
        super().__init__(); self.w=nn.Linear(h,1)
    def forward(self,x):
        a=torch.softmax(self.w(x).squeeze(-1),dim=-1)
        return (x*a.unsqueeze(-1)).sum(1)


class LightningLSTM_KAN(nn.Module):
    """
    BiLSTM with KAN classification head.
    Architecture: ResidualMLP embedding → BiLSTM → TempAttn → KAN head
    The KAN head replaces the MLP head from v5, following Chen et al. 2026.
    """
    def __init__(self, n_feat, embed=256, hidden=512, layers=3, drop=0.3):
        super().__init__()
        if not KAN_AVAILABLE:
            raise ImportError("efficient-kan required for BiLSTM-KAN")
        self.emb  = ResidualMLP(n_feat, embed)
        self.lstm = nn.LSTM(embed, hidden, layers, batch_first=True,
                            bidirectional=True,
                            dropout=drop if layers>1 else 0.)
        self.attn = TempAttn(hidden*2)
        # KAN head replaces MLP head — learnable spline activations
        self.head = EfficientKAN(
            layers_hidden=[hidden*2, 32, 1],
            grid_size=3,
            spline_order=3,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
            grid_range=[-4., 4.],
        )
    def forward(self, x):
        B, T, C = x.shape
        e       = self.emb(x.view(B*T, C)).view(B, T, -1)
        o, _    = self.lstm(e)
        ctx     = self.attn(o)                     # (B, hidden*2)
        return self.head(ctx).squeeze(-1)           # (B,)


def stage_bilstm_kan():
    if not KAN_AVAILABLE:
        raise SystemExit("Install efficient-kan:  pip install efficient-kan")

    print(f"\n{'='*60}")
    print("STAGE 4b — BiLSTM-KAN  (KAN head, Chen et al. 2026)")
    print(f"{'='*60}")

    ckpt_fp   = MODEL_DIR / "bilstm_kan_v5.pt"
    result_fp = MODEL_DIR / "result_bilstm_kan_v5.json"

    if result_fp.exists() and ckpt_fp.exists():
        print("  Result file exists — skipping "
              "(delete result_bilstm_kan_v5.json to rerun)")
        return json.loads(result_fp.read_text())

    # ── load temporal arrays (reuse from v5 BiLSTM) ──────────────────
    arr_dir = MODEL_DIR / "arrays_v5"
    if not (arr_dir / "X_tr.npy").exists():
        raise SystemExit(
            "arrays_v5/ not found. Run ml_pipeline_v5.py Stage 4 first "
            "to build temporal arrays, then rerun this script.")

    print("  Loading temporal arrays (reusing from v5) ...")
    X_tr=np.load(arr_dir/"X_tr.npy"); y_tr=np.load(arr_dir/"y_tr.npy")
    X_va=np.load(arr_dir/"X_va.npy"); y_va=np.load(arr_dir/"y_va.npy")
    X_te=np.load(arr_dir/"X_te.npy"); y_te=np.load(arr_dir/"y_te.npy")
    print(f"  X_tr: {X_tr.shape}  lightning={y_tr.sum():,}")
    gc.collect()

    BATCH    = 2048
    EPOCHS   = 40
    PATIENCE = 8
    LR       = 1e-3

    np.random.seed(42)
    tr_idx = balanced_idx(y_tr, neg_ratio=20)
    print(f"  Sampler: {len(tr_idx):,} samples  ({len(tr_idx)//BATCH} steps/epoch)")

    ds_tr = TemporalDS(X_tr, y_tr)
    ds_va = TemporalDS(X_va, y_va)
    ds_te = TemporalDS(X_te, y_te)

    dl_tr = DataLoader(ds_tr, BATCH, sampler=SubsetRandomSampler(tr_idx),
                       num_workers=4, pin_memory=True, persistent_workers=True)
    dl_va = DataLoader(ds_va, BATCH*2, shuffle=False,
                       num_workers=4, pin_memory=True, persistent_workers=True)
    dl_te = DataLoader(ds_te, BATCH*2, shuffle=False,
                       num_workers=4, pin_memory=True, persistent_workers=True)

    model = LightningLSTM_KAN(len(FEATURE_COLS), 256, 512, 3, 0.3).to(DEVICE)
    n_p   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  BiLSTM-KAN params: {n_p:,}  (vs BiLSTM v5: 16,123,522)")

    # Update KAN grid in the head using a sample of attention outputs
    # (done after first forward pass — grid update requires actual data)
    print("  KAN head grid will be updated after first epoch.")

    crit  = FocalLoss(0.75, 2.0)
    opt   = torch.optim.AdamW(model.parameters(), LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=EPOCHS, eta_min=LR*0.01)

    best_aucpr = 0.; best_thr = 0.5; pat = 0; hist = []
    grid_updated = False

    print(f"\n  {'Ep':>3}  {'Loss':>8}  {'AUC-ROC':>8}  {'AUC-PR':>10}  "
          f"{'TSS':>7}  {'LR':>9}")
    print("  " + "-"*58)

    def _infer(dl):
        model.eval()
        probs = []
        with torch.no_grad():
            for Xb,_ in dl:
                probs.append(
                    torch.sigmoid(
                        model(Xb.to(DEVICE, non_blocking=True))
                    ).cpu().numpy())
        return np.concatenate(probs)

    for ep in range(1, EPOCHS+1):
        model.train()
        tloss = nb = 0
        ctx_samples = []  # collect attention outputs for grid update

        for Xb, yb in dl_tr:
            Xb = Xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out  = model(Xb)
            loss = crit(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tloss += loss.item(); nb += 1

            # Collect a sample of attention outputs for grid update
            if not grid_updated and len(ctx_samples) < 20:
                with torch.no_grad():
                    B,T,C = Xb.shape
                    e   = model.emb(Xb.view(B*T,C)).view(B,T,-1)
                    o,_ = model.lstm(e)
                    ctx = model.attn(o)
                    ctx_samples.append(ctx.detach())

        sched.step()

        # Update KAN grid after first epoch
        if not grid_updated:
            ctx_all = torch.cat(ctx_samples, dim=0)
            model.head.update_grid_from_samples(ctx_all)
            del ctx_all, ctx_samples
            grid_updated = True
            print(f"  KAN head grid updated after epoch 1.")

        probs_va = _infer(dl_va)
        m = compute_metrics(y_va, probs_va, n_boot=0)
        print(f"  {ep:3d}  {tloss/nb:8.5f}  {m['auc_roc']:8.4f}  "
              f"{m['auc_pr']:10.6f}  {m['tss']:7.4f}  "
              f"{opt.param_groups[0]['lr']:9.2e}")
        hist.append({"ep":ep, **m})

        if m["auc_pr"] > best_aucpr:
            best_aucpr=m["auc_pr"]; best_thr=m["thr"]; pat=0
            torch.save({"ep":ep,"state":model.state_dict(),
                        "thr":best_thr,"metrics":m}, ckpt_fp)
        else:
            pat += 1
            if pat >= PATIENCE:
                print(f"\n  Early stop ep={ep}  best AUC-PR={best_aucpr:.6f}")
                break

    pd.DataFrame(hist).to_csv(MODEL_DIR/"bilstm_kan_v5_history.csv", index=False)

    # ── test evaluation ──────────────────────────────────────────────
    ckpt = torch.load(ckpt_fp, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state"])

    prob_te = _infer(dl_te)
    m_te    = compute_metrics(y_te.astype(int), prob_te,
                              thr=best_thr, n_boot=500)
    print_metrics("BiLSTM-KAN — Test Set", m_te)
    print(classification_report(y_te.astype(int),
                                (prob_te>=best_thr).astype(int),
                                target_names=["no-lt","lt"], digits=4))

    np.save(MODEL_DIR/"bilstm_kan_v5_prob_te.npy", prob_te.astype(np.float32))
    np.save(MODEL_DIR/"bilstm_kan_v5_y_te.npy",    y_te.astype(np.int8))

    result = {"test":m_te, "best_epoch":int(ckpt["ep"]), "val_thr":best_thr}
    with open(result_fp,"w") as f: json.dump(result, f, indent=2, default=str)
    print(f"  Saved → result_bilstm_kan_v5.json")
    return result


# ════════════════════════════════════════════════════════════════════
#  COMPARISON TABLE — all 6 models
# ════════════════════════════════════════════════════════════════════

def print_comparison():
    print(f"\n{'='*75}")
    print("COMPLETE MODEL COMPARISON (6 models)")
    print(f"{'='*75}")
    rows = [
        ("lr",           "Logistic Regression"),
        ("rf",           "Random Forest"),
        ("xgb",          "XGBoost"),
        ("kan",          "KAN (standalone)"),
        ("bilstm",       "BiLSTM-Attn"),
        ("bilstm_kan",   "BiLSTM-KAN"),
    ]
    print(f"  {'Model':22s} {'AUC-ROC':>8} {'AUC-PR':>10} "
          f"{'TSS':>7} {'TSS CI':>15} {'POD':>7} {'FAR':>7}")
    print("  " + "-"*80)
    for key, label in rows:
        fp = MODEL_DIR / f"result_{key}_v5.json"
        if not fp.exists(): continue
        d = json.loads(fp.read_text())
        m = d.get("test", d)
        if not isinstance(m, dict): continue
        ci = (f"[{m['tss_ci_lo']:.4f},{m['tss_ci_hi']:.4f}]"
              if "tss_ci_lo" in m else "      N/A      ")
        print(f"  {label:22s} {m['auc_roc']:8.4f} "
              f"{m['auc_pr']:10.6f} {m['tss']:7.4f} "
              f"{ci:>15} {m['pod']:7.4f} {m['far']:7.4f}")

    # Save summary
    summary = {}
    for key, label in rows:
        fp = MODEL_DIR / f"result_{key}_v5.json"
        if fp.exists():
            summary[key] = json.loads(fp.read_text())
    out = MODEL_DIR / "results_summary_v6_kan.json"
    with open(out,"w") as f: json.dump(summary, f, indent=2, default=str)
    print(f"\n  Full summary → {out.name}")


# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["kan","bilstm_kan"],
                    help="Run only one stage")
    args = ap.parse_args()

    t0 = datetime.now(timezone.utc)
    print(f"\nStarted : {t0.isoformat()}")
    print(f"PAPER_DIR : {PAPER_DIR}")

    # Verify prerequisites
    for f in ["scaler_v5.pkl","feature_medians_v5.pkl"]:
        if not (MODEL_DIR/f).exists():
            raise SystemExit(f"Missing {MODEL_DIR/f} — run ml_pipeline_v5.py first")
    for split in ["train","val","test"]:
        if not (FUSED_DIR/f"ml_{split}.parquet").exists():
            raise SystemExit(f"Missing ml_{split}.parquet — run fusion first")

    if args.only == "kan":
        stage_kan()
    elif args.only == "bilstm_kan":
        stage_bilstm_kan()
    else:
        stage_kan()
        stage_bilstm_kan()

    print_comparison()

    elapsed = (datetime.now(timezone.utc)-t0).total_seconds()/3600
    print(f"\nDone. Elapsed: {elapsed:.2f} hours")
