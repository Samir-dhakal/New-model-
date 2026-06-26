"""
PRISM — Tier A | Main Entrypoint: Analyzer
===========================================
Orchestrates all pipeline stages and provides batch-processing utilities.

Public API
----------
analyze_file(file_path: str | Path) -> dict
    Full analysis for a single audio file.  Returns:
        {
            "file_path":       str,
            "domain":          str,
            "artifact_score":  float,
            "vocoder_score":   float,
            "gan_score":       float,
            "diffusion_score": float,
            "sub_scores":      dict,
            "flags":           list[str],
            "prediction":      str,         # "real" | "synthetic"
        }

analyze_dataset(folder_path, output_csv, threshold=0.5) -> None
    Batch-analyses all audio files under *folder_path* and writes results
    as a CSV.  Also runs parameter sweep over multiple thresholds and
    prints a classification-metrics table.
"""

from __future__ import annotations

import os
import csv
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessor import preprocess
from .domain       import classify_domain
from .detectors    import vocoder_score, gan_score, diffusion_score
from .aggregator   import aggregate_scores

# ─── Supported audio extensions ───────────────────────────────────────────────
_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

# ─── Default decision threshold ───────────────────────────────────────────────
DEFAULT_THRESHOLD = 0.5

# ─── Parameter sweep thresholds ───────────────────────────────────────────────
SWEEP_THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60]


def analyze_file(file_path: str | Path, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Run the full PRISM Tier-A pipeline on a single audio file.

    Parameters
    ----------
    file_path:
        Path to the audio file.
    threshold:
        Decision boundary for "real" vs "synthetic" (default 0.5).

    Returns
    -------
    dict
        Full result dictionary (see module docstring).
    """
    file_path = str(file_path)

    # Stage 1 — Preprocess
    p = preprocess(file_path)

    # Stage 2 — Domain classification
    domain = classify_domain(p)

    # Stage 3 — Artifact detectors (parallel in design, sequential here)
    v_score = vocoder_score(p, domain)
    g_score = gan_score(p)
    d_score = diffusion_score(p)

    # Stage 4 — Aggregation
    final_score, flags = aggregate_scores(v_score, g_score, d_score, domain)

    prediction = "synthetic" if final_score >= threshold else "real"

    return {
        "file_path":       file_path,
        "domain":          domain,
        "artifact_score":  round(final_score, 4),
        "vocoder_score":   round(v_score, 4),
        "gan_score":       round(g_score, 4),
        "diffusion_score": round(d_score, 4),
        "sub_scores": {
            "vocoder":   round(v_score, 4),
            "gan":       round(g_score, 4),
            "diffusion": round(d_score, 4),
        },
        "flags":      flags,
        "prediction": prediction,
    }


def analyze_dataset(
    folder_path: str | Path,
    output_csv: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    ground_truth_csv: str | Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Batch-analyse all audio files in *folder_path*.

    Parameters
    ----------
    folder_path:
        Root directory to search for audio files (recursive).
    output_csv:
        Destination path for the results CSV.
    threshold:
        Primary decision threshold (default 0.5).
    ground_truth_csv:
        Optional CSV with columns ``filename`` and ``label`` (0=real, 1=synthetic).
        When provided, a parameter sweep is run and classification metrics are
        printed for each threshold in ``SWEEP_THRESHOLDS``.
    verbose:
        Print progress to stdout.

    Returns
    -------
    pd.DataFrame
        Results dataframe (also written to *output_csv*).
    """
    folder_path = Path(folder_path)
    output_csv  = Path(output_csv)

    # ── Discover audio files ─────────────────────────────────────────────────
    audio_files = [
        p for p in folder_path.rglob("*")
        if p.suffix.lower() in _AUDIO_EXTENSIONS
    ]

    if not audio_files:
        print(f"[PRISM] No audio files found under: {folder_path}")
        return pd.DataFrame()

    if verbose:
        print(f"[PRISM] Found {len(audio_files)} audio file(s) — starting analysis …")

    # ── Analyse ──────────────────────────────────────────────────────────────
    rows: list[dict] = []
    for i, fpath in enumerate(audio_files, start=1):
        if verbose:
            print(f"  [{i:>4}/{len(audio_files)}] {fpath.name}", end=" … ", flush=True)
        try:
            result = analyze_file(fpath, threshold=threshold)
            rows.append({
                "filename":        fpath.name,
                "domain":          result["domain"],
                "artifact_score":  result["artifact_score"],
                "vocoder_score":   result["vocoder_score"],
                "gan_score":       result["gan_score"],
                "diffusion_score": result["diffusion_score"],
                "flags":           "|".join(result["flags"]),
                "prediction":      result["prediction"],
            })
            if verbose:
                print(f'{result["artifact_score"]:.3f} → {result["prediction"]}')
        except Exception as exc:
            if verbose:
                print(f"ERROR — {exc}")
            rows.append({
                "filename":        fpath.name,
                "domain":          "error",
                "artifact_score":  -1.0,
                "vocoder_score":   -1.0,
                "gan_score":       -1.0,
                "diffusion_score": -1.0,
                "flags":           "error",
                "prediction":      "error",
            })

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    if verbose:
        print(f"\n[PRISM] Results written → {output_csv}")

    # ── Optional parameter sweep ──────────────────────────────────────────────
    if ground_truth_csv is not None:
        _run_threshold_sweep(df, ground_truth_csv, verbose=verbose)

    return df


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _run_threshold_sweep(
    df: pd.DataFrame,
    ground_truth_csv: str | Path,
    *,
    verbose: bool = True,
) -> None:
    """Print a precision/recall/F1/accuracy table for each sweep threshold.

    Expects *ground_truth_csv* to have columns ``filename`` (str) and
    ``label`` (int: 0=real, 1=synthetic).
    """
    gt = pd.read_csv(ground_truth_csv)
    merged = df.merge(gt, on="filename", how="inner")

    if merged.empty:
        print("[PRISM] ⚠ No matching filenames between results and ground truth.")
        return

    y_true = merged["label"].values.astype(int)
    scores  = merged["artifact_score"].values

    header = f"{'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Accuracy':>10}"
    sep    = "-" * len(header)

    if verbose:
        print(f"\n[PRISM] Threshold Sweep Results\n{sep}\n{header}\n{sep}")

    for thr in SWEEP_THRESHOLDS:
        y_pred = (scores >= thr).astype(int)

        tp = int(np.sum((y_pred == 1) & (y_true == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))
        tn = int(np.sum((y_pred == 0) & (y_true == 0)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )
        accuracy  = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

        if verbose:
            print(
                f"{thr:>10.2f} {precision:>10.4f} {recall:>8.4f} "
                f"{f1:>8.4f} {accuracy:>10.4f}"
            )

    if verbose:
        print(sep)
