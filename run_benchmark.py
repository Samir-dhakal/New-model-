"""
PRISM — ASVspoof 2021 LA Benchmark Runner
==========================================
Converts ASVspoof 2021 LA labels → labels.csv, then runs PRISM Tier A
analyze_dataset() to produce a full benchmark report.

Usage (from the project root):
    python run_benchmark.py

Output:
    results/
        labels.csv          ← auto-generated from ASVspoof keys
        benchmark_scores.csv ← per-file PRISM scores
        benchmark_report.txt ← human-readable summary + threshold sweep
"""

from __future__ import annotations

import os
import sys
import time
import textwrap
from pathlib import Path

import pandas as pd

# ── Path configuration ────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent
DATA_DIR     = ROOT / "data" / "asvspoof2021"
AUDIO_DIR    = DATA_DIR / "ASVspoof2021_LA_eval" / "flac"
KEYS_FILE    = DATA_DIR / "keys" / "LA" / "CM" / "trial_metadata.txt"
RESULTS_DIR  = ROOT / "results"
LABELS_CSV   = RESULTS_DIR / "labels.csv"
SCORES_CSV   = RESULTS_DIR / "benchmark_scores.csv"
REPORT_FILE  = RESULTS_DIR / "benchmark_report.txt"

# How many files to evaluate (set to None to run ALL ~150k files — takes hours)
MAX_FILES = 500   # ← change to None for full dataset


def check_paths() -> bool:
    """Verify dataset is in the right place before starting."""
    ok = True
    if not AUDIO_DIR.exists():
        print(f"[ERROR] Audio folder not found:\n        {AUDIO_DIR}")
        print("        → Extract ASVspoof2021_LA_eval.tar.gz so that")
        print(f"          .flac files are inside:\n          {AUDIO_DIR}")
        ok = False
    if not KEYS_FILE.exists():
        print(f"[ERROR] Keys file not found:\n        {KEYS_FILE}")
        print("        → Extract LA-keys-full.tar.gz so that")
        print(f"          trial_metadata.txt is at:\n          {KEYS_FILE}")
        ok = False
    return ok


def build_labels_csv() -> pd.DataFrame:
    """
    Parse ASVspoof 2021 trial_metadata.txt and write labels.csv.

    trial_metadata.txt columns (space-separated):
        speaker  utterance_id  -  system_id  key  ...
    'key' is "bonafide" (real=0) or "spoof" (synthetic=1).
    """
    print("[PRISM] Parsing ASVspoof 2021 labels …")

    rows = []
    with open(KEYS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            utt_id = parts[1]          # e.g. LA_E_1000147
            key    = parts[4]          # "bonafide" or "spoof"
            label  = 0 if key == "bonafide" else 1
            rows.append({"filename": f"{utt_id}.flac", "label": label})

    df_labels = pd.DataFrame(rows)

    # Optionally cap to MAX_FILES (balanced: equal real / synthetic)
    if MAX_FILES is not None:
        real  = df_labels[df_labels["label"] == 0].head(MAX_FILES // 2)
        synth = df_labels[df_labels["label"] == 1].head(MAX_FILES // 2)
        df_labels = pd.concat([real, synth]).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"[PRISM] Capped to {len(df_labels)} files "
              f"({len(real)} real + {len(synth)} synthetic)")
    else:
        print(f"[PRISM] Total files in labels: {len(df_labels):,} "
              f"({(df_labels['label']==0).sum():,} real, "
              f"{(df_labels['label']==1).sum():,} synthetic)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_labels.to_csv(LABELS_CSV, index=False)
    print(f"[PRISM] labels.csv written → {LABELS_CSV}\n")
    return df_labels


def run_prism(df_labels: pd.DataFrame) -> pd.DataFrame:
    """Run PRISM Tier A on every file listed in labels."""
    sys.path.insert(0, str(ROOT))
    from prism.sonic.tier_a import analyze_dataset

    # Build a temporary folder symlink isn't needed — analyze_dataset recurses
    # We pass the audio folder directly; labels CSV filters implicitly via merge
    print("[PRISM] Starting Tier A analysis …")
    t0 = time.time()

    df_scores = analyze_dataset(
        folder_path      = AUDIO_DIR,
        output_csv       = SCORES_CSV,
        ground_truth_csv = LABELS_CSV,
        verbose          = True,
    )

    elapsed = time.time() - t0
    print(f"\n[PRISM] Analysis complete in {elapsed:.1f}s "
          f"({elapsed/max(1,len(df_scores)):.2f}s per file)")
    return df_scores


def write_report(df_scores: pd.DataFrame) -> None:
    """Generate a human-readable benchmark report."""
    if df_scores.empty:
        print("[PRISM] No scores to report.")
        return

    # Merge with labels for metric computation
    df_labels = pd.read_csv(LABELS_CSV)
    merged    = df_scores.merge(df_labels, on="filename", how="inner")

    if merged.empty:
        print("[PRISM] Warning: no filenames matched between scores and labels.")
        return

    import numpy as np
    SWEEP = [0.40, 0.45, 0.50, 0.55, 0.60]
    y_true  = merged["label"].values
    scores  = merged["artifact_score"].values

    lines = []
    lines.append("=" * 62)
    lines.append("  PRISM Tier A — ASVspoof 2021 LA  Benchmark Report")
    lines.append("=" * 62)
    lines.append(f"  Files evaluated : {len(merged):,}")
    lines.append(f"  Real (bonafide) : {(y_true==0).sum():,}")
    lines.append(f"  Synthetic (spoof): {(y_true==1).sum():,}")
    lines.append(f"  Score range      : [{scores.min():.3f}, {scores.max():.3f}]")
    lines.append(f"  Score mean       : {scores.mean():.3f}")
    lines.append("")
    lines.append("  Domain distribution:")
    for dom in ("speech", "music", "environmental"):
        n = (merged["domain"] == dom).sum()
        lines.append(f"    {dom:<15}: {n:,}")
    lines.append("")
    lines.append("  Threshold Sweep")
    lines.append("  " + "-" * 56)
    lines.append(f"  {'Threshold':>9} {'Precision':>10} {'Recall':>8} "
                 f"{'F1':>8} {'Accuracy':>10} {'TP':>6} {'FP':>6} {'FN':>6}")
    lines.append("  " + "-" * 56)

    best_f1, best_thr = 0.0, 0.5
    for thr in SWEEP:
        y_pred = (scores >= thr).astype(int)
        tp = int(np.sum((y_pred==1) & (y_true==1)))
        fp = int(np.sum((y_pred==1) & (y_true==0)))
        fn = int(np.sum((y_pred==0) & (y_true==1)))
        tn = int(np.sum((y_pred==0) & (y_true==0)))
        prec = tp/(tp+fp) if (tp+fp) else 0.0
        rec  = tp/(tp+fn) if (tp+fn) else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        acc  = (tp+tn)/len(y_true)
        marker = " ◄ best F1" if f1 > best_f1 else ""
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
        lines.append(
            f"  {thr:>9.2f} {prec:>10.4f} {rec:>8.4f} "
            f"{f1:>8.4f} {acc:>10.4f} {tp:>6} {fp:>6} {fn:>6}{marker}"
        )
    lines.append("  " + "-" * 56)
    lines.append(f"\n  Best threshold : {best_thr:.2f}  (F1 = {best_f1:.4f})")
    lines.append("=" * 62)

    report = "\n".join(lines)
    print("\n" + report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(f"\n[PRISM] Report saved → {REPORT_FILE}")
    print(f"[PRISM] Scores CSV  → {SCORES_CSV}")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(textwrap.dedent("""
    ╔══════════════════════════════════════════════════════════════╗
    ║         PRISM Tier A — ASVspoof 2021 LA Benchmark           ║
    ╚══════════════════════════════════════════════════════════════╝
    """))

    if not check_paths():
        print("\n[PRISM] ✗ Dataset not found. Please check the paths above.")
        sys.exit(1)

    df_labels = build_labels_csv()
    df_scores = run_prism(df_labels)
    write_report(df_scores)

    print("\n[PRISM] ✓ Benchmark complete.")
