"""
SC-SAFS: Shortcut-Constrained Stability-Aware Feature Selection
for Lightweight Cross-Dataset Network Intrusion Detection (NF-UQ-NIDS-v2)

Run in a single Kaggle Notebook cell (CPU, free tier, 30 GB RAM).
Auto-targets:
  /kaggle/input/datasets/aryashah2k/nfuqnidsv2-network-intrusion-detection-dataset/NF-UQ-NIDS-v2.csv
Outputs:
  /kaggle/working/sc_safs_results.zip  (JSON summary, CSV tables, 6 x 300-DPI IEEE figures)
"""

import glob
import io
import json
import os
import pickle
import random
import shutil
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---- Configuration ----
OUT_DIR = "/kaggle/working/sc_safs_outputs" if os.path.exists("/kaggle/working") else "sc_safs_outputs"
os.makedirs(OUT_DIR, exist_ok=True)
ZIP_BASE = "/kaggle/working/sc_safs_results" if os.path.exists("/kaggle/working") else "sc_safs_results"

DATA_PATH = "/kaggle/input/datasets/aryashah2k/nfuqnidsv2-network-intrusion-detection-dataset/NF-UQ-NIDS-v2.csv"
SEEDS = [42, 123, 2026]
CLASS_CAP = 30000          # Exact uniform reservoir cap per (domain, binary class) -> up to 60k/domain
TRAIN_PER_DOMAIN = 30000   # Equal-weight training rows per source domain (3 x 30k = 90k train flows)
SEL_PER_DOMAIN = 10000     # Subsample per source domain for MI/ET importance scoring
K_VALUES = [8, 12, 16, 20]
HEADLINE_K = 12
ALPHA, BETA, GAMMA, DELTA = 0.50, 0.25, 0.25, 0.15

DROP_COLS = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack", "DNS_QUERY_ID"}
META_COLS = {"Label", "Dataset"}
PORT_COLS = {"L4_SRC_PORT", "L4_DST_PORT"}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def canonical_domain(name: str) -> str:
    s = str(name).lower()
    if "unsw" in s:
        return "NF-UNSW-NB15-v2"
    if "bot" in s:
        return "NF-BoT-IoT-v2"
    if "ton" in s:
        return "NF-ToN-IoT-v2"
    if "cic" in s or "2018" in s:
        return "NF-CSE-CIC-IDS2018-v2"
    return str(name)


def resolve_csv_path() -> str:
    if os.path.exists(DATA_PATH):
        return DATA_PATH
    cands = sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True))
    for p in cands:
        if "uq" in os.path.basename(p).lower():
            return p
    if cands:
        return cands[0]
    raise FileNotFoundError("Could not find NF-UQ-NIDS-v2.csv under /kaggle/input.")


def safe_float32(df: pd.DataFrame, cols: list) -> np.ndarray:
    arr = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    np.clip(arr, -1e15, 1e15, out=arr)
    return arr.astype(np.float32)


def stratified_sub(X: np.ndarray, y: np.ndarray, max_rows: int, seed: int):
    if len(y) <= max_rows:
        return X, y
    rng = np.random.RandomState(seed)
    i0 = np.where(y == 0)[0]
    i1 = np.where(y == 1)[0]
    if len(i0) == 0 or len(i1) == 0:
        idx = rng.choice(len(y), size=max_rows, replace=False)
        return X[idx], y[idx]
    p1 = len(i1) / len(y)
    n1 = int(round(max_rows * p1))
    n0 = max_rows - n1
    floor = min(1000, len(i0), len(i1))
    if n1 < floor:
        n1, n0 = floor, min(len(i0), max_rows - floor)
    elif n0 < floor:
        n0, n1 = floor, min(len(i1), max_rows - floor)
    n0 = min(n0, len(i0))
    n1 = min(n1, len(i1))
    idx = np.concatenate([rng.choice(i0, n0, replace=False), rng.choice(i1, n1, replace=False)])
    rng.shuffle(idx)
    return X[idx], y[idx]


def load_domains_reservoir(path: str, class_cap: int = CLASS_CAP, seed: int = 42):
    """
    Exact uniform random-key reservoir sampling per (domain, binary class) across the entire CSV.
    Eliminates file-order bias even when rows are sorted by dataset or attack type.
    """
    t0 = time.time()
    header = [c.strip() for c in pd.read_csv(path, nrows=0).columns]
    feat_cols = [c for c in header if c not in DROP_COLS and c not in META_COLS]
    usecols = feat_cols + ["Label", "Dataset"]
    print(f"Loading {path}")
    print(f"Using {len(feat_cols)} NetFlow-v2 features (dropped: {sorted(DROP_COLS & set(header))})")

    rng = np.random.RandomState(seed)
    # (domain, cls) -> (keys_array, data_array)
    reservoir = {}
    raw_counts = {}  # domain -> [benign, attack]

    chunksize = 500000
    total_rows = 0
    for ci, chunk in enumerate(pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False)):
        chunk.columns = [c.strip() for c in chunk.columns]
        total_rows += len(chunk)
        dom_series = chunk["Dataset"].astype(str).map(canonical_domain)
        y_all = pd.to_numeric(chunk["Label"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
        X_all = safe_float32(chunk, feat_cols)

        for dom in dom_series.unique():
            dmask = (dom_series == dom).to_numpy()
            rc = raw_counts.setdefault(dom, [0, 0])
            for cls in (0, 1):
                cmask = dmask & (y_all == cls)
                cnt = int(cmask.sum())
                if cnt == 0:
                    continue
                rc[cls] += cnt
                Xc = X_all[cmask]
                kc = rng.random(cnt)
                key = (dom, cls)
                if key not in reservoir:
                    if cnt > class_cap:
                        keep = np.argpartition(kc, class_cap)[:class_cap]
                        reservoir[key] = (kc[keep], Xc[keep])
                    else:
                        reservoir[key] = (kc, Xc)
                else:
                    old_k, old_X = reservoir[key]
                    # Fast pre-filter: only keep new rows smaller than current max key when full
                    if len(old_k) >= class_cap:
                        thresh = old_k.max()
                        cand = kc < thresh
                        if not np.any(cand):
                            continue
                        kc, Xc = kc[cand], Xc[cand]
                    comb_k = np.concatenate([old_k, kc])
                    comb_X = np.vstack([old_X, Xc])
                    if len(comb_k) > class_cap:
                        keep = np.argpartition(comb_k, class_cap)[:class_cap]
                        reservoir[key] = (comb_k[keep], comb_X[keep])
                    else:
                        reservoir[key] = (comb_k, comb_X)

        if (ci + 1) % 10 == 0:
            print(f"  [read] {total_rows:>10,} rows scanned | elapsed={time.time() - t0:5.1f}s")

    print(f"Finished scanning {total_rows:,} total rows in {time.time() - t0:.1f}s\n")

    domains = {}
    dataset_stats = {}
    for dom in sorted(raw_counts.keys()):
        parts_X, parts_y = [], []
        for cls in (0, 1):
            if (dom, cls) in reservoir:
                _, Xc = reservoir[(dom, cls)]
                parts_X.append(Xc)
                parts_y.append(np.full(len(Xc), cls, dtype=np.int32))
        if len(parts_y) < 2:
            print(f"Skipping {dom}: missing one class.")
            continue
        Xd = np.vstack(parts_X)
        yd = np.concatenate(parts_y)
        perm = rng.permutation(len(yd))
        domains[dom] = (Xd[perm], yd[perm])
        r0, r1 = raw_counts[dom]
        s0, s1 = int((yd == 0).sum()), int((yd == 1).sum())
        dataset_stats[dom] = {
            "raw_total": r0 + r1,
            "raw_benign": r0,
            "raw_attack": r1,
            "raw_attack_pct": round(100.0 * r1 / max(1, r0 + r1), 2),
            "sample_total": s0 + s1,
            "sample_benign": s0,
            "sample_attack": s1,
        }
        print(f"  {dom:24s} | raw={r0+r1:>10,} (atk {dataset_stats[dom]['raw_attack_pct']:5.2f}%) | sample={s0+s1:>6,} (ben={s0:,}, atk={s1:,})")

    return domains, feat_cols, dataset_stats


def minmax_norm(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    return np.zeros_like(arr) if (hi - lo < 1e-12) else (arr - lo) / (hi - lo)


def compute_relevance_stability(src_imp: dict, seed: int):
    doms = sorted(src_imp.keys())
    comb_list, mi_list, et_list = [], [], []
    for dom in doms:
        Xd, yd = src_imp[dom]
        Xs, ys = stratified_sub(Xd, yd, SEL_PER_DOMAIN, seed)
        mi = mutual_info_classif(Xs, ys, random_state=seed, n_neighbors=5)
        et = ExtraTreesClassifier(n_estimators=80, max_depth=14, n_jobs=-1, random_state=seed, class_weight="balanced")
        et.fit(Xs, ys)
        mi_n = minmax_norm(mi)
        et_n = minmax_norm(et.feature_importances_)
        mi_list.append(mi_n)
        et_list.append(et_n)
        comb_list.append(0.5 * mi_n + 0.5 * et_n)
    M = np.vstack(comb_list)
    R = np.mean(M, axis=0)
    C = 1.0 - np.clip(np.std(M, axis=0) / 0.5, 0.0, 1.0)
    return R, C, np.mean(mi_list, axis=0), np.mean(et_list, axis=0)


def compute_domain_leakage(src_imp: dict, n_feats: int, seed: int):
    """Class-conditional source-only shortcut leakage D(j) in [0, 1]. Zero target access."""
    doms = sorted(src_imp.keys())
    pairs = [(doms[i], doms[j]) for i in range(len(doms)) for j in range(i + 1, len(doms))]
    rng = np.random.RandomState(seed)
    sep = {0: np.zeros(n_feats), 1: np.zeros(n_feats)}
    for cls in (0, 1):
        ps = np.zeros((len(pairs), n_feats), dtype=np.float64)
        for pi, (da, db) in enumerate(pairs):
            Xa, ya = src_imp[da]
            Xb, yb = src_imp[db]
            ma, mb = Xa[ya == cls], Xb[yb == cls]
            if len(ma) < 50 or len(mb) < 50:
                continue
            cap = 3500
            if len(ma) > cap:
                ma = ma[rng.choice(len(ma), cap, replace=False)]
            if len(mb) > cap:
                mb = mb[rng.choice(len(mb), cap, replace=False)]
            ydom = np.concatenate([np.zeros(len(ma)), np.ones(len(mb))])
            Xp = np.vstack([ma, mb])
            for fi in range(n_feats):
                col = Xp[:, fi]
                if np.std(col) < 1e-12:
                    ps[pi, fi] = 0.0
                else:
                    ps[pi, fi] = 2.0 * abs(roc_auc_score(ydom, col) - 0.5)
        sep[cls] = np.mean(ps, axis=0)
    D = np.maximum(sep[0], sep[1])
    return D, sep[0], sep[1]


def greedy_select(scores: np.ndarray, corr_mat: np.ndarray, k: int, delta: float) -> list:
    n = len(scores)
    sel, rem = [], set(range(n))
    for _ in range(min(k, n)):
        best_j, best_v = None, -1e18
        for j in rem:
            pen = max(abs(corr_mat[j, m]) for m in sel) if (sel and delta > 0) else 0.0
            v = scores[j] - delta * pen
            if v > best_v:
                best_v, best_j = v, j
        sel.append(best_j)
        rem.remove(best_j)
    return sel


def nogueira_stability(masks: np.ndarray) -> float:
    M, d = masks.shape
    if M < 2 or d == 0:
        return 1.0
    k_bar = masks.sum(axis=1).mean()
    if k_bar == 0 or k_bar == d:
        return 1.0
    pf = masks.mean(axis=0)
    s2 = (M / (M - 1.0)) * np.mean(pf * (1.0 - pf))
    return float(1.0 - s2 / ((k_bar / d) * (1.0 - k_bar / d)))


def domain_classifier_auc(src_imp: dict, idxs: list, seed: int) -> float:
    rng = np.random.RandomState(seed)
    Xs, ys = [], []
    for di, dom in enumerate(sorted(src_imp.keys())):
        Xd, _ = src_imp[dom]
        n = min(4000, len(Xd))
        r = rng.choice(len(Xd), n, replace=False)
        Xs.append(Xd[r][:, idxs])
        ys.append(np.full(n, di))
    X, y = np.vstack(Xs), np.concatenate(ys)
    perm = rng.permutation(len(y))
    sp = int(0.7 * len(y))
    clf = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=seed)
    clf.fit(X[perm[:sp]], y[perm[:sp]])
    proba = clf.predict_proba(X[perm[sp:]])
    return float(roc_auc_score(y[perm[sp:]], proba, multi_class="ovr", average="macro"))


def build_models(seed: int):
    return {
        "LogisticRegression": LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=14, min_samples_leaf=5,
            n_jobs=-1, class_weight="balanced_subsample", random_state=seed
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=100, max_depth=16, min_samples_leaf=4,
            n_jobs=-1, class_weight="balanced_subsample", random_state=seed
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120, max_depth=6, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0
        ),
    }


def eval_metrics(y_true: np.ndarray, y_proba: np.ndarray, thresh: float = 0.5):
    y_pred = (y_proba >= thresh).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "attack_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fpr": float(fp / max(1, fp + tn)),
        "fnr": float(fn / max(1, fn + tp)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) == 2 else 0.5,
        "pr_auc": float(average_precision_score(y_true, y_proba)) if len(np.unique(y_true)) == 2 else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def make_figures(res_df, ks_df, diag_df, dauc_df, agg_cm, stability_summary):
    order = ["Full", "MI", "RF_Imp", "mRMR_Corr", "Stability_Only", "Shortcut_Only", "SC_SAFS", "SC_SAFS_NoPorts"]
    xgb = res_df[res_df["model"] == "XGBoost"].groupby("selector")[["balanced_acc", "macro_f1", "fpr"]].mean()
    xgb = xgb.reindex([o for o in order if o in xgb.index])

    # Fig 2: Selector comparison bar chart
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    x = np.arange(len(xgb))
    w = 0.25
    ax.bar(x - w, xgb["balanced_acc"], w, label="Balanced Acc.", color="#1f4e79")
    ax.bar(x, xgb["macro_f1"], w, label="Macro-F1", color="#2e8b57")
    ax.bar(x + w, xgb["fpr"], w, label="FPR (lower better)", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels(xgb.index, rotation=22, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), frameon=False)
    ax.set_title("Leave-One-Dataset-Out Performance by Selector (XGBoost)")
    fig.savefig(os.path.join(OUT_DIR, "fig2_selector_comparison.png"))
    plt.close(fig)

    # Fig 3: Radar profile (mirrors friend's Fig. 3 style)
    sc_mean = res_df[(res_df["selector"] == "SC_SAFS") & (res_df["model"] == "XGBoost")][
        ["balanced_acc", "precision", "recall", "macro_f1", "roc_auc"]
    ].mean()
    labels = ["Bal. Acc.", "Precision", "Recall", "Macro-F1", "ROC-AUC"]
    vals_pct = [sc_mean["balanced_acc"] * 100, sc_mean["precision"] * 100, sc_mean["recall"] * 100,
                sc_mean["macro_f1"] * 100, sc_mean["roc_auc"] * 100]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    fig = plt.figure(figsize=(4.4, 4.2))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles + [angles[0]], vals_pct + [vals_pct[0]], "o-", linewidth=2, color="#1f4e79", label="SC-SAFS + XGBoost")
    ax.fill(angles + [angles[0]], vals_pct + [vals_pct[0]], alpha=0.2, color="#1f4e79")
    ax.set_thetagrids(np.degrees(angles), labels)
    ax.set_ylim(0, 108)
    for ang, vp in zip(angles, vals_pct):
        ax.text(ang, min(104, vp + 8), f"{vp:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.set_title("LODO Performance Profile of SC-SAFS", pad=18)
    fig.savefig(os.path.join(OUT_DIR, "fig3_radar_profile.png"))
    plt.close(fig)

    # Fig 4: Feature budget curve (k = 8, 12, 16, 20)
    k_agg = ks_df.groupby(["selector", "k"])[["balanced_acc", "fpr"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    sty = {"SC_SAFS": ("#1f4e79", "o"), "mRMR_Corr": ("#d97706", "s"), "RF_Imp": ("#6b7280", "^")}
    for sn, (col, mk) in sty.items():
        sub = k_agg[k_agg["selector"] == sn].sort_values("k")
        axes[0].plot(sub["k"], sub["balanced_acc"], marker=mk, color=col, label=sn, linewidth=1.8)
        axes[1].plot(sub["k"], sub["fpr"], marker=mk, color=col, label=sn, linewidth=1.8)
    axes[0].set_title("Balanced Accuracy vs. k")
    axes[0].set_xlabel("Selected Features (k)")
    axes[0].set_ylabel("Mean LODO Bal. Acc.")
    axes[0].grid(alpha=0.3)
    axes[0].legend(frameon=False)
    axes[1].set_title("False Positive Rate vs. k")
    axes[1].set_xlabel("Selected Features (k)")
    axes[1].set_ylabel("Mean LODO FPR")
    axes[1].grid(alpha=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig4_k_budget_curve.png"))
    plt.close(fig)

    # Fig 5: Aggregated LODO confusion matrix
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(agg_cm, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Benign", "Attack"]); ax.set_yticklabels(["Benign", "Attack"])
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    ax.set_title("Aggregated LODO Confusion Matrix\n(SC-SAFS + XGBoost)")
    thresh = agg_cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = 100.0 * agg_cm[i, j] / max(1, agg_cm[i].sum())
            ax.text(j, i, f"{agg_cm[i, j]:,}\n({pct:.1f}%)", ha="center", va="center",
                    color="white" if agg_cm[i, j] > thresh else "black", fontsize=8.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig5_confusion_matrix.png"))
    plt.close(fig)

    # Fig 6: Relevance vs. Domain-Shortcut Leakage scatter
    fmean = diag_df.groupby("feature")[["relevance_R", "stability_C", "leakage_D", "sc_safs_psi"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    sc = ax.scatter(fmean["leakage_D"], fmean["relevance_R"], c=fmean["stability_C"],
                    cmap="viridis", s=58, edgecolor="k", linewidth=0.4, alpha=0.9)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Cross-Source Stability C(j)")
    label_df = pd.concat([fmean.nlargest(5, "leakage_D"), fmean.nlargest(5, "sc_safs_psi")]).drop_duplicates("feature")
    for _, row in label_df.iterrows():
        ax.annotate(row["feature"], (row["leakage_D"], row["relevance_R"]),
                    fontsize=6.2, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Class-Conditional Domain-Shortcut Leakage D(j)")
    ax.set_ylabel("Cross-Source Relevance R(j)")
    ax.set_title("Relevance vs. Shortcut Leakage (NF-UQ-NIDS-v2)")
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig6_leakage_vs_relevance.png"))
    plt.close(fig)

    # Fig 7: Multivariate domain-separability AUC & Nogueira stability
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    d_agg = dauc_df.groupby("selector")["src_domain_auc"].mean().sort_values(ascending=True)
    axes[0].barh(d_agg.index, d_agg.values, color=["#1f4e79" if s == "SC_SAFS" else "#94a3b8" for s in d_agg.index])
    axes[0].set_xlim(0.5, 1.02)
    axes[0].set_xlabel("Source-Domain AUC (lower = less leakage)")
    axes[0].set_title("Domain Separability")
    axes[0].grid(axis="x", alpha=0.3)
    st_items = sorted(stability_summary.items(), key=lambda kv: kv[1])
    axes[1].barh([k for k, _ in st_items], [v for _, v in st_items],
                 color=["#2e8b57" if k == "SC_SAFS" else "#94a3b8" for k, _ in st_items])
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Nogueira Stability (higher = better)")
    axes[1].set_title("Cross-Fold Stability")
    axes[1].grid(axis="x", alpha=0.3)
    fig.savefig(os.path.join(OUT_DIR, "fig7_leakage_and_stability.png"))
    plt.close(fig)


def main():
    t_start = time.time()
    path = resolve_csv_path()
    domains, feat_cols, dataset_stats = load_domains_reservoir(path, class_cap=CLASS_CAP, seed=42)
    dom_names = sorted(domains.keys())
    n_feats = len(feat_cols)

    all_rows, k_sweep_rows, diag_rows, dauc_rows, sens_rows = [], [], [], [], []
    selector_masks = {}
    agg_cm = np.zeros((2, 2), dtype=np.int64)
    port_pen = np.array([1e6 if c in PORT_COLS else 0.0 for c in feat_cols])

    for target_dom in dom_names:
        src_names = [d for d in dom_names if d != target_dom]
        print(f"\n=== LODO FOLD: TEST = {target_dom} ===")

        for seed in SEEDS:
            set_seed(seed)
            # Fit median imputer strictly on pooled source data
            pooled_src = np.vstack([domains[sn][0] for sn in src_names])
            medians = np.nanmedian(pooled_src, axis=0)
            medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)

            src_imp = {}
            Xtr_parts, ytr_parts = [], []
            for sn in src_names:
                Xd = domains[sn][0].copy()
                inds = np.where(np.isnan(Xd))
                Xd[inds] = np.take(medians, inds[1])
                yd = domains[sn][1]
                src_imp[sn] = (Xd, yd)
                Xs, ys = stratified_sub(Xd, yd, TRAIN_PER_DOMAIN, seed)
                Xtr_parts.append(Xs); ytr_parts.append(ys)

            X_test_raw = domains[target_dom][0].copy()
            inds_t = np.where(np.isnan(X_test_raw))
            X_test_raw[inds_t] = np.take(medians, inds_t[1])
            y_test = domains[target_dom][1]

            X_train_raw = np.vstack(Xtr_parts).astype(np.float32)
            y_train = np.concatenate(ytr_parts).astype(np.int32)

            scaler = RobustScaler()
            X_train_sc = np.clip(scaler.fit_transform(X_train_raw.astype(np.float64)), -20.0, 20.0).astype(np.float32)
            X_test_sc = np.clip(scaler.transform(X_test_raw.astype(np.float64)), -20.0, 20.0).astype(np.float32)

            R, C, mi_avg, rf_avg = compute_relevance_stability(src_imp, seed)
            D, D_ben, D_atk = compute_domain_leakage(src_imp, n_feats, seed)
            corr_mat = np.nan_to_num(np.corrcoef(X_train_sc.astype(np.float64), rowvar=False), nan=0.0)

            psi_sc = ALPHA * R + BETA * C - GAMMA * D
            psi_stab = ALPHA * R + BETA * C
            psi_leak = ALPHA * R - GAMMA * D

            if seed == SEEDS[0]:
                for fi, fn in enumerate(feat_cols):
                    diag_rows.append({
                        "fold_target": target_dom, "feature": fn,
                        "relevance_R": round(float(R[fi]), 4),
                        "stability_C": round(float(C[fi]), 4),
                        "leakage_D": round(float(D[fi]), 4),
                        "leakage_D_ben": round(float(D_ben[fi]), 4),
                        "leakage_D_atk": round(float(D_atk[fi]), 4),
                        "sc_safs_psi": round(float(psi_sc[fi]), 4),
                    })

            selectors = {
                "Full": list(range(n_feats)),
                "MI": list(np.argsort(-mi_avg)[:HEADLINE_K]),
                "RF_Imp": list(np.argsort(-rf_avg)[:HEADLINE_K]),
                "mRMR_Corr": greedy_select(mi_avg, corr_mat, HEADLINE_K, DELTA),
                "Stability_Only": greedy_select(psi_stab, corr_mat, HEADLINE_K, DELTA),
                "Shortcut_Only": greedy_select(psi_leak, corr_mat, HEADLINE_K, DELTA),
                "SC_SAFS": greedy_select(psi_sc, corr_mat, HEADLINE_K, DELTA),
                "SC_SAFS_NoPorts": greedy_select(psi_sc - port_pen, corr_mat, HEADLINE_K, DELTA),
            }

            for sname, idxs in selectors.items():
                if sname != "Full":
                    mask = np.zeros(n_feats, dtype=np.int32)
                    mask[idxs] = 1
                    selector_masks.setdefault(sname, []).append(mask)

            if seed == SEEDS[0]:
                for sname in ("Full", "MI", "RF_Imp", "Stability_Only", "SC_SAFS", "SC_SAFS_NoPorts"):
                    dauc_rows.append({
                        "fold_target": target_dom, "selector": sname,
                        "n_features": len(selectors[sname]),
                        "src_domain_auc": round(domain_classifier_auc(src_imp, selectors[sname], seed), 4),
                    })
                # Weight sensitivity check (XGBoost, seed 42)
                for (a, b, g) in ((0.70, 0.15, 0.15), (0.50, 0.25, 0.25), (0.40, 0.20, 0.40), (0.40, 0.40, 0.20)):
                    idxs_s = greedy_select(a * R + b * C - g * D, corr_mat, HEADLINE_K, DELTA)
                    clf_s = build_models(seed)["XGBoost"]
                    clf_s.fit(X_train_raw[:, idxs_s], y_train)
                    ms = eval_metrics(y_test, clf_s.predict_proba(X_test_raw[:, idxs_s])[:, 1])
                    sens_rows.append({"target_domain": target_dom, "alpha": a, "beta": b, "gamma": g,
                                      "balanced_acc": ms["balanced_acc"], "macro_f1": ms["macro_f1"], "fpr": ms["fpr"]})

            for sname, idxs in selectors.items():
                for mname, clf in build_models(seed).items():
                    Xtr = X_train_sc[:, idxs] if mname == "LogisticRegression" else X_train_raw[:, idxs]
                    Xte = X_test_sc[:, idxs] if mname == "LogisticRegression" else X_test_raw[:, idxs]
                    t0 = time.perf_counter()
                    clf.fit(Xtr, y_train)
                    fit_s = time.perf_counter() - t0
                    pn = min(10000, len(Xte))
                    t1 = time.perf_counter()
                    _ = clf.predict_proba(Xte[:pn])
                    inf_us = (time.perf_counter() - t1) * 1e6 / max(1, pn)
                    proba = clf.predict_proba(Xte)[:, 1]
                    met = eval_metrics(y_test, proba)
                    buf = io.BytesIO()
                    pickle.dump(clf, buf)
                    all_rows.append({
                        "target_domain": target_dom, "seed": seed, "selector": sname,
                        "n_features": len(idxs), "model": mname,
                        "fit_s": round(fit_s, 3), "inf_us_per_flow": round(inf_us, 3),
                        "model_kb": round(len(buf.getvalue()) / 1024.0, 1),
                        "selected_features": ";".join([feat_cols[i] for i in idxs]) if sname != "Full" else "ALL",
                        **met,
                    })
                    if sname == "SC_SAFS" and mname == "XGBoost":
                        agg_cm += np.array([[met["tn"], met["fp"]], [met["fn"], met["tp"]]])

            for k in K_VALUES:
                for sname, scv in (("RF_Imp", rf_avg), ("mRMR_Corr", mi_avg), ("SC_SAFS", psi_sc)):
                    idxs = list(np.argsort(-scv)[:k]) if sname == "RF_Imp" else greedy_select(scv, corr_mat, k, DELTA)
                    clf_k = build_models(seed)["XGBoost"]
                    clf_k.fit(X_train_raw[:, idxs], y_train)
                    met_k = eval_metrics(y_test, clf_k.predict_proba(X_test_raw[:, idxs])[:, 1])
                    k_sweep_rows.append({"target_domain": target_dom, "seed": seed, "selector": sname, "k": k, **met_k})

            print(f"  seed={seed} done ({time.time() - t_start:.0f}s elapsed) | SC_SAFS: {[feat_cols[i] for i in selectors['SC_SAFS']]}")

    # Save CSVs & JSON
    res_df = pd.DataFrame(all_rows)
    ks_df = pd.DataFrame(k_sweep_rows)
    diag_df = pd.DataFrame(diag_rows)
    dauc_df = pd.DataFrame(dauc_rows)
    sens_df = pd.DataFrame(sens_rows)

    res_df.to_csv(os.path.join(OUT_DIR, "lodo_all_runs.csv"), index=False)
    ks_df.to_csv(os.path.join(OUT_DIR, "k_sweep_xgb.csv"), index=False)
    diag_df.to_csv(os.path.join(OUT_DIR, "feature_diagnostics.csv"), index=False)
    dauc_df.to_csv(os.path.join(OUT_DIR, "domain_separability_auc.csv"), index=False)
    sens_df.to_csv(os.path.join(OUT_DIR, "weight_sensitivity.csv"), index=False)

    stability_summary = {sn: round(nogueira_stability(np.vstack(ms)), 4) for sn, ms in selector_masks.items()}

    sc_vec = res_df[res_df["selector"] == "SC_SAFS"].sort_values(["target_domain", "seed", "model"])["balanced_acc"].values
    wilcoxon_tests = {}
    for base in ("Full", "MI", "RF_Imp", "mRMR_Corr", "Stability_Only", "Shortcut_Only", "SC_SAFS_NoPorts"):
        b_vec = res_df[res_df["selector"] == base].sort_values(["target_domain", "seed", "model"])["balanced_acc"].values
        diff = sc_vec - b_vec
        pval = 1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(sc_vec, b_vec).pvalue)
        wilcoxon_tests[f"SC_SAFS_vs_{base}"] = {"mean_diff_bal_acc": round(float(diff.mean()), 4), "wilcoxon_p": round(pval, 5)}

    per_dom_xgb = (
        res_df[(res_df["model"] == "XGBoost") & (res_df["selector"].isin(["Full", "MI", "RF_Imp", "Stability_Only", "SC_SAFS", "SC_SAFS_NoPorts"]))]
        .groupby(["target_domain", "selector"])[["balanced_acc", "macro_f1", "fpr", "pr_auc", "mcc", "roc_auc"]]
        .mean().round(4).reset_index()
    )
    per_dom_xgb.to_csv(os.path.join(OUT_DIR, "per_domain_xgb.csv"), index=False)

    fmean = diag_df.groupby("feature")[["relevance_R", "stability_C", "leakage_D", "leakage_D_ben", "leakage_D_atk", "sc_safs_psi"]].mean().round(4).reset_index()
    fmean.to_csv(os.path.join(OUT_DIR, "feature_scores_mean.csv"), index=False)

    summary_cols = ["balanced_acc", "macro_f1", "attack_f1", "precision", "recall", "fpr", "mcc", "roc_auc", "pr_auc", "fit_s", "inf_us_per_flow", "model_kb"]
    by_sel_model = res_df.groupby(["selector", "model"])[summary_cols].mean().round(4).reset_index()
    by_sel_model.to_csv(os.path.join(OUT_DIR, "summary_selector_model.csv"), index=False)

    summary_json = {
        "runtime_seconds": round(time.time() - t_start, 2),
        "n_domains": len(dom_names),
        "domains": dom_names,
        "n_features_total": n_feats,
        "feature_names": feat_cols,
        "headline_k": HEADLINE_K,
        "weights": {"alpha": ALPHA, "beta": BETA, "gamma": GAMMA, "delta": DELTA},
        "seeds": SEEDS,
        "dataset_stats": dataset_stats,
        "nogueira_stability": stability_summary,
        "domain_auc_mean": dauc_df.groupby("selector")["src_domain_auc"].mean().round(4).to_dict(),
        "overall_by_selector": res_df.groupby("selector")[summary_cols].mean().round(4).to_dict(orient="index"),
        "xgb_by_selector": res_df[res_df["model"] == "XGBoost"].groupby("selector")[summary_cols].mean().round(4).to_dict(orient="index"),
        "per_domain_xgb": per_dom_xgb.to_dict(orient="records"),
        "weight_sensitivity_mean": sens_df.groupby(["alpha", "beta", "gamma"])[["balanced_acc", "macro_f1", "fpr"]].mean().round(4).reset_index().to_dict(orient="records"),
        "wilcoxon_bal_acc": wilcoxon_tests,
        "top_15_features_by_psi": fmean.nlargest(15, "sc_safs_psi").to_dict(orient="records"),
        "top_10_leakage_features": fmean.nlargest(10, "leakage_D").to_dict(orient="records"),
        "agg_confusion_matrix_xgb_sc_safs": agg_cm.tolist(),
    }
    with open(os.path.join(OUT_DIR, "results_summary.json"), "w") as f:
        json.dump(summary_json, f, indent=2)

    make_figures(res_df, ks_df, diag_df, dauc_df, agg_cm, stability_summary)
    zip_path = shutil.make_archive(ZIP_BASE, "zip", OUT_DIR)
    print(f"\nALL DONE in {time.time() - t_start:.1f}s! Download: {zip_path}")


if __name__ == "__main__":
    main()
