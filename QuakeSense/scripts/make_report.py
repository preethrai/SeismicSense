"""
make_report.py - builds every plot / table screenshot / number for the slides.

Run from the QuakeSense repo root, AFTER the three pipeline scripts:
    python make_report.py                 # (optionally: --catalog-n 120)

Reads (from the current directory):
    seismic_dataset_v3_{X_raw,X_ml,X_warmup,X_baseline}.npy, seismic_dataset_v3_meta.csv
    crnn_test_results.npz                 (written by the extra lines added to train.py)
    sta_lta_validation_grid_search.csv    (written by tune_sta_lta)
Writes everything into ./report/
"""
import argparse
import io
import os
import shutil

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

try:
    from obspy.signal.trigger import classic_sta_lta
except ImportError:  # obspy is in requirements.txt, so this should not happen
    classic_sta_lta = None

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
FS = 40                 # Hz
ONSET_S = 5             # earthquake onset, seconds into the 30 s evaluation window
WARMUP_S = 25           # warm-up length, seconds
N_FRAMES = 30           # one decision per second
BASELINE_COLS = ["rms", "median_abs", "std", "p95_abs"]   # order from calculate_baseline_features

BLUE = "#257de0"        # CRNN / earthquake
ORANGE = "#f47230"      # STA/LTA / noise
INK = "#222222"
GRID = "#dddddd"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "legend.frameon": False,
})

OUT = "report"
os.makedirs(OUT, exist_ok=True)


def save_fig(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path}")


def text_png(text, name, title=None):
    """Render monospaced text to a PNG (for 'screenshot' items)."""
    lines = text.rstrip("\n").split("\n")
    width = max(len(l) for l in lines)
    fig = plt.figure(figsize=(max(6, width * 0.092), 0.26 * len(lines) + 0.6))
    fig.patch.set_facecolor("white")
    if title:
        fig.text(0.01, 0.99, title, va="top", fontweight="bold", fontsize=11)
    fig.text(0.01, 0.94 if title else 0.99, "\n".join(lines), va="top",
             family="monospace", fontsize=9)
    save_fig(fig, name)


def emit(text, name, title=None):
    """Print + save as .txt + render as PNG."""
    print(text)
    with open(os.path.join(OUT, name + ".txt"), "w") as f:
        f.write(text)
    text_png(text, name + ".png", title)


def header(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


# ----------------------------------------------------------------------------
# Args + load
# ----------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="seismic_dataset_v3")
ap.add_argument("--catalog-n", type=int, default=None,
                help="number of events the USGS catalog returned (see generate_dataset log), "
                     "used to report skipped events")
ap.add_argument("--sample", type=int, default=None,
                help="dataset index of the test earthquake to show in Plot 6 "
                     "(default: the one with median CRNN latency)")
ap.add_argument("--retrain", action="store_true",
                help="re-run src/train.py even if crnn_test_results.npz already exists")
args = ap.parse_args()

X_raw = np.load(f"{args.prefix}_X_raw.npy")
X_ml = np.load(f"{args.prefix}_X_ml.npy")
X_warm = np.load(f"{args.prefix}_X_warmup.npy")
X_base = np.load(f"{args.prefix}_X_baseline.npy")
meta = pd.read_csv(f"{args.prefix}_meta.csv")
assert len(meta) == len(X_raw) == len(X_base), "dataset files are out of sync"

# ----------------------------------------------------------------------------
# Slide 5 - Dataset
# ----------------------------------------------------------------------------
header("SLIDE 5 - Dataset")
n_pos, n_neg = int((meta.label == 1).sum()), int((meta.label == 0).sum())
station_by_label = pd.crosstab(meta.station, meta.label.map({1: "earthquake", 0: "noise"}),
                               margins=True, margins_name="total")
emit(f"Final N = {len(meta)}\nPositive (earthquake) = {n_pos}\nNegative (noise)      = {n_neg}\n\n"
     f"Count per station (and label):\n{station_by_label.to_string()}\n",
     "slide05_dataset", "Slide 5 - Dataset")

# ----------------------------------------------------------------------------
# Slide 8 - Preprocessing screenshots
# ----------------------------------------------------------------------------
header("SLIDE 8 - Screenshot 1: original data")
buf = io.StringIO()
meta.info(buf=buf)
emit(f"meta.head():\n{meta.head().to_string()}\n\nmeta.shape = {meta.shape}\n\n"
     f"meta.info():\n{buf.getvalue()}\n"
     f"X_raw {X_raw.shape} | X_ml {X_ml.shape} | X_warmup {X_warm.shape} | X_baseline {X_base.shape}\n",
     "slide08_shot1_original", "Screenshot 1 - original data")

header("SLIDE 8 - Screenshot 2: cleaning summary")
nonfinite = ~(np.isfinite(X_raw).all(1) & np.isfinite(X_ml).all(1) &
              np.isfinite(X_warm).all(1) & np.isfinite(X_base).all(1))
flat = (np.ptp(X_raw, axis=1) == 0) | (X_raw.std(axis=1) < 1e-8)
zero_frac = (X_raw == 0).mean(axis=1)
padded = (zero_frac >= 0.10) & ~flat           # >=10 % exactly-zero samples = padded/gappy
pos_ids = meta.loc[meta.label == 1, "event_id"]
dup_events = int(pos_ids.duplicated().sum())
clean = ~(nonfinite | flat | padded)

skipped_line = (f"Skipped events (catalog {args.catalog_n} -> kept {n_pos}): "
                f"{args.catalog_n - n_pos}" if args.catalog_n is not None else
                "Skipped events: pass --catalog-n <catalog size> (see generate_dataset log "
                "'positive i/N' lines)")
nan_tbl = meta.isna().sum().to_string()
emit(f"NaN counts per meta column:\n{nan_tbl}\n"
     f"  (event_id / magnitude are NaN for noise windows by design)\n\n"
     f"Windows with NaN/inf in any array : {int(nonfinite.sum())}\n"
     f"Duplicate event_ids (positives)   : {dup_events}\n"
     f"Flat windows (no variation)       : {int(flat.sum())}\n"
     f"Padded/gappy windows (>=10% zeros): {int(padded.sum())}\n"
     f"{skipped_line}\n"
     f"Windows removed in total          : {int((~clean).sum())}\n",
     "slide08_shot2_cleaning", "Screenshot 2 - cleaning summary")

header("SLIDE 8 - Screenshot 3: cleaned data")
mc = meta[clean]
emit(f"Final N = {len(mc)}\nEarthquake = {int((mc.label == 1).sum())}\n"
     f"Noise      = {int((mc.label == 0).sum())}\n"
     f"(shape X_raw after cleaning: {X_raw[clean].shape})\n",
     "slide08_shot3_cleaned", "Screenshot 3 - cleaned data")

# From here on: analysis on the cleaned windows only.
Xr, Xb, M = X_raw[clean], X_base[clean], meta[clean].reset_index(drop=True)
feat = pd.DataFrame(Xb, columns=BASELINE_COLS)
df = pd.concat([M, feat], axis=1)
df["peak_after_onset"] = np.abs(Xr[:, ONSET_S * FS:]).max(axis=1)
mags = df.loc[df.label == 1, "magnitude"].dropna()

# ----------------------------------------------------------------------------
# Slide 9 / 13 - univariate
# ----------------------------------------------------------------------------
header("SLIDE 9 - Univariate plots")


def mag_hist(ax, big=False):
    ax.hist(mags, bins=np.arange(np.floor(mags.min() * 2) / 2, mags.max() + 0.5, 0.25),
            color=BLUE, edgecolor="white", linewidth=1.2)
    ax.set_xlabel("Event magnitude (Mw)")
    ax.set_ylabel("Number of events")
    ax.set_title("Distribution of event magnitudes")
    ax.grid(axis="x", visible=False)
    ax.annotate(f"n = {len(mags)}   median M{mags.median():.1f}", xy=(0.98, 0.95),
                xycoords="axes fraction", ha="right", va="top", color=INK)


fig, ax = plt.subplots(figsize=(6.5, 4))
mag_hist(ax)
save_fig(fig, "plot1_magnitude_hist.png")

fig, ax = plt.subplots(figsize=(4.5, 4.5))
bp = ax.boxplot(df["rms"], widths=0.45, patch_artist=True, showfliers=True,
                boxprops=dict(facecolor=BLUE, alpha=0.35, edgecolor=BLUE),
                medianprops=dict(color=INK, linewidth=2),
                flierprops=dict(marker="o", markersize=4, markerfacecolor=BLUE,
                                markeredgecolor="white", alpha=0.7))
ax.set_yscale("log")
ax.set_xticks([1], ["all windows"])
ax.set_ylabel("Warm-up RMS (counts, log scale)")
ax.set_title("Warm-up RMS")
ax.grid(axis="x", visible=False)
save_fig(fig, "plot2_warmup_rms_box.png")

# ----------------------------------------------------------------------------
# Slide 10 - bivariate
# ----------------------------------------------------------------------------
header("SLIDE 10 - Bivariate (Plot 3)")
pos = df[(df.label == 1) & df.magnitude.notna()]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
a1.scatter(pos.magnitude, pos.peak_after_onset, s=28, color=BLUE, edgecolor="white", linewidth=0.8)
a1.set_yscale("log")
a1.set_xlabel("Event magnitude (Mw)")
a1.set_ylabel("Peak |amplitude| after 5 s onset (log)")
a1.set_title("Magnitude vs peak amplitude")
groups = [df.loc[df.label == 1, "rms"], df.loc[df.label == 0, "rms"]]
bp = a2.boxplot(groups, widths=0.5, patch_artist=True,
                medianprops=dict(color=INK, linewidth=2),
                flierprops=dict(marker="o", markersize=3.5, alpha=0.6, markeredgecolor="white"))
for patch, c in zip(bp["boxes"], (BLUE, ORANGE)):
    patch.set(facecolor=c, alpha=0.4, edgecolor=c)
a2.set_yscale("log")
a2.set_xticks([1, 2], ["earthquake", "noise"])
a2.set_ylabel("Warm-up RMS (log)")
a2.set_title("Warm-up RMS by label")
a2.grid(axis="x", visible=False)
fig.tight_layout()
save_fig(fig, "plot3_bivariate.png")

# ----------------------------------------------------------------------------
# Slide 11 - correlation heatmap
# ----------------------------------------------------------------------------
header("SLIDE 11 - Multivariate (Plot 4)")
cdf = df[BASELINE_COLS + ["label", "magnitude"]]
corr = cdf.corr()          # pairwise: magnitude only exists for earthquakes
fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
ax.set_yticks(range(len(corr)), corr.index)
ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.values[i, j]
        ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.6 else INK, fontsize=10)
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Correlation of warm-up features")
save_fig(fig, "plot4_corr_heatmap.png")
print("  note: magnitude is only defined for earthquakes, so its correlations use earthquake rows only")

# ----------------------------------------------------------------------------
# Slide 12 - statistical summary
# ----------------------------------------------------------------------------
header("SLIDE 12 - Statistical summary")
emit(df[["magnitude"] + BASELINE_COLS].describe().T.to_string(float_format=lambda v: f"{v:,.4g}"),
     "slide12_shot4_describe", "Screenshot 4 - describe()")
emit(f"label.value_counts():\n{df.label.value_counts().to_string()}\n\n"
     f"station.value_counts():\n{df.station.value_counts().to_string()}\n",
     "slide12_shot5_value_counts", "Screenshot 5 - value_counts()")

# Slide 13 - bigger copy
header("SLIDE 13 - Plot 5")
fig, ax = plt.subplots(figsize=(10, 5.5))
mag_hist(ax, big=True)
ax.title.set_fontsize(16)
save_fig(fig, "plot5_magnitude_hist_large.png")

# ----------------------------------------------------------------------------
# Model results (need train.py output + STA/LTA grid search)
# ----------------------------------------------------------------------------
res_path, grid_path = "crnn_test_results.npz", "sta_lta_validation_grid_search.csv"

# If the results files are not here yet, produce them by running the repo's own
# src/train.py and src/sta_lta.py (nothing in the repo is edited or re-implemented).
if args.retrain or not os.path.exists(res_path) or not os.path.exists(grid_path):
    import runpy
    import sys
    sys.path.insert(0, os.getcwd())
    if not os.path.exists("src/train.py"):
        raise SystemExit("Run this from the QuakeSense repo root (src/train.py not found), "
                         f"or place {res_path} and {grid_path} next to this script.")
    if args.retrain or not os.path.exists(res_path):
        header("Running src/train.py to get CRNN test predictions (this trains the model)")
        import torch
        ns = runpy.run_path("src/train.py", init_globals={"nn": torch.nn})  # nn: train.py forgets this import
        np.savez(res_path, y_pred_proba=ns["y_pred_proba"], y_test=ns["y_test"],
                 test_sample_ids=ns["test_sample_ids"], frame_times=ns["frame_times"])
        print(f"saved {res_path}")
    if not os.path.exists(grid_path):
        header("Running src/sta_lta.py grid search")
        runpy.run_path("src/sta_lta.py")

res = np.load(res_path)
y_proba, y_test = res["y_pred_proba"], res["y_test"]
test_ids = res["test_sample_ids"]             # indices into the ORIGINAL (uncleaned) arrays
frame_times = res["frame_times"]
grid = pd.read_csv(grid_path).sort_values("f1", ascending=False).reset_index(drop=True)
best = grid.iloc[0]


def evaluate(pred, y):
    """Frame-level metrics + event-level detection on (n_samples, N_FRAMES) arrays."""
    yf, pf = y.flatten().astype(int), pred.flatten().astype(int)
    is_pos = y.max(axis=1) == 1
    post = np.arange(pred.shape[1]) >= ONSET_S
    lat, det = [], 0
    for p in pred[is_pos]:
        hit = np.where(p[post] == 1)[0]
        if len(hit):
            det += 1
            lat.append(float(hit[0]))             # frames are 1 s apart -> seconds after onset
    neg = pred[~is_pos]
    return dict(
        precision=precision_score(yf, pf, zero_division=0),
        recall=recall_score(yf, pf, zero_division=0),
        f1=f1_score(yf, pf, zero_division=0),
        n_pos=int(is_pos.sum()), detected=det, missed=int(is_pos.sum()) - det,
        detection_rate=det / max(1, int(is_pos.sum())),
        mean_latency=float(np.mean(lat)) if lat else float("nan"),
        median_latency=float(np.median(lat)) if lat else float("nan"),
        fp_sample_rate=float(neg.max(axis=1).mean()) if len(neg) else 0.0,
        latencies=lat,
    )


crnn_pred = (y_proba > 0.5).astype(int)
crnn = evaluate(crnn_pred, y_test)


def sta_lta_ratio(idx, sta_s, lta_s):
    sig = np.concatenate([X_warm[idx], X_raw[idx]]).astype(np.float64)
    nsta = max(1, int(sta_s * FS))
    nlta = max(nsta + 1, int(lta_s * FS))
    return classic_sta_lta(sig, nsta, nlta)


def sta_lta_predict(ids, sta_s, lta_s, thr):
    out = np.zeros((len(ids), N_FRAMES), dtype=int)
    for r, idx in enumerate(ids):
        ratio = sta_lta_ratio(idx, sta_s, lta_s)
        for t in range(N_FRAMES):
            out[r, t] = ratio[min(int((WARMUP_S + t) * FS), len(ratio) - 1)] >= thr
    return out


stalta = evaluate(sta_lta_predict(test_ids, best.sta, best.lta, best.threshold), y_test)

# ----------------------------------------------------------------------------
# Slide 14 - Plot 6: one test earthquake, three aligned panels
# ----------------------------------------------------------------------------
header("SLIDE 14 - Plot 6")
is_pos_test = y_test.max(axis=1) == 1
if args.sample is not None:
    row = int(np.where(test_ids == args.sample)[0][0])
else:
    cand = []
    for r in np.where(is_pos_test)[0]:
        hit = np.where(crnn_pred[r, ONSET_S:] == 1)[0]
        if len(hit):
            cand.append((hit[0], r))
    cand.sort()
    row = cand[len(cand) // 2][1] if cand else int(np.where(is_pos_test)[0][0])
sid = int(test_ids[row])
ratio = sta_lta_ratio(sid, best.sta, best.lta)[WARMUP_S * FS:]
t_wave = np.arange(X_ml.shape[1]) / FS
fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
ax[0].plot(t_wave, X_ml[sid], color=INK, linewidth=0.8)
ax[0].set_ylabel("Normalised\namplitude")
ax[1].plot(t_wave[:len(ratio)], ratio, color=ORANGE, linewidth=1.4)
ax[1].axhline(best.threshold, color=ORANGE, linestyle="--", linewidth=1)
ax[1].text(29.8, best.threshold, f" threshold {best.threshold:g}", ha="right", va="bottom",
           color=INK, fontsize=9)
ax[1].set_ylabel(f"STA/LTA ratio\n({best.sta:g} s / {best.lta:g} s)")
ax[2].step(frame_times, y_proba[row], where="post", color=BLUE, linewidth=2)
ax[2].axhline(0.5, color=BLUE, linestyle="--", linewidth=1)
ax[2].set_ylim(-0.02, 1.02)
ax[2].set_ylabel("CRNN probability")
ax[2].set_xlabel("Time in evaluation window (s)")
for a in ax:
    a.axvline(ONSET_S, color="#c0392b", linewidth=1.5)
ax[2].text(ONSET_S + 0.2, 0.08, "onset (5 s)", color="#c0392b", va="bottom")
mag = meta.loc[sid, "magnitude"]
fig.suptitle(f"Test earthquake M{mag:.1f}, station {meta.loc[sid, 'station']} "
             f"(dataset index {sid})", fontweight="bold", y=0.995)
fig.tight_layout()
save_fig(fig, "plot6_example_earthquake.png")

# ----------------------------------------------------------------------------
# Slide 15 - Plots 7 & 8
# ----------------------------------------------------------------------------
header("SLIDE 15 - Plots 7 & 8")
labels = ["Precision", "Recall", "F1", "Detection rate"]
keys = ["precision", "recall", "f1", "detection_rate"]
x, w = np.arange(len(labels)), 0.36
fig, ax = plt.subplots(figsize=(8, 4.6))
for off, d, name, c in ((-w / 2, crnn, "CRNN", BLUE), (w / 2, stalta, "Best STA/LTA", ORANGE)):
    vals = [d[k] for k in keys]
    bars = ax.bar(x + off, vals, w - 0.03, label=name, color=c)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.12)
ax.set_title("CRNN vs STA/LTA on the held-out test set")
ax.grid(axis="x", visible=False)
ax.legend(loc="lower right")
save_fig(fig, "plot7_metrics_bar.png")

fig, ax = plt.subplots(figsize=(4.6, 4.4))
names, vals = ["CRNN", "STA/LTA"], [crnn["mean_latency"], stalta["mean_latency"]]
bars = ax.bar(names, vals, color=[BLUE, ORANGE], width=0.5)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f} s", ha="center")
ax.set_ylabel("Mean detection latency after onset (s)")
ax.set_title("Detection latency")
ax.grid(axis="x", visible=False)
top = np.nanmax(vals) if np.isfinite(vals).any() else 0
ax.set_ylim(0, max(top * 1.2, 1.0))
save_fig(fig, "plot8_latency_bar.png")

# ----------------------------------------------------------------------------
# Slides 15, 16, 18 - numbers
# ----------------------------------------------------------------------------
header("SLIDES 15/16/18 - numbers")
rep = classification_report(y_test.flatten().astype(int), crnn_pred.flatten(),
                            target_names=["no event", "event"], zero_division=0)
v = best  # validation row from the CSV
numbers = (
    f"--- CRNN TEST classification report (per 1 s frame) ---\n{rep}\n"
    f"--- CRNN detection (test set) ---\n"
    f"Detected: {crnn['detected']} / {crnn['n_pos']}   Missed: {crnn['missed']}\n"
    f"Detection rate: {crnn['detection_rate']:.2%}\n"
    f"Mean latency: {crnn['mean_latency']:.2f} s   Median latency: {crnn['median_latency']:.2f} s\n"
    f"False-alarm rate on noise windows: {crnn['fp_sample_rate']:.2%}\n\n"
    f"--- Best STA/LTA (picked by VALIDATION F1 from the grid search) ---\n"
    f"STA = {v.sta:g} s   LTA = {v.lta:g} s   threshold = {v.threshold:g}\n"
    f"VALIDATION: F1 {v.f1:.3f} | recall {v.recall:.3f} | detection rate {v.detection_rate:.2%} | "
    f"latency {v.mean_latency:.2f} s | false-positive rate {v.false_positive_sample_rate:.2%}\n"
    f"TEST (same config, same test windows as the CRNN): F1 {stalta['f1']:.3f} | "
    f"recall {stalta['recall']:.3f} | detection rate {stalta['detection_rate']:.2%} | "
    f"latency {stalta['mean_latency']:.2f} s | false-positive rate {stalta['fp_sample_rate']:.2%}\n\n"
    f"--- Top 10 of sta_lta_validation_grid_search.csv ---\n{grid.head(10).to_string(index=False)}\n"
)
emit(numbers, "numbers_slides_15_16_18", "Results")
shutil.copy(grid_path, os.path.join(OUT, grid_path))
print(f"\nDone. Everything is in ./{OUT}/")