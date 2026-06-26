"""
PRISM — Tier A | Stage 2: Domain Classifier
=============================================
Rule-based spectral domain classifier.  No ML — purely heuristic.

Public API
----------
classify_domain(preprocess_dict: dict) -> str
    Returns one of: "speech" | "music" | "environmental"

Decision logic (first match wins)
----------------------------------
1.  ZCR_mean > 0.15  AND  spectral_centroid_mean < 3 000 Hz  →  "speech"
2.  spectral_rolloff_mean > 6 000 Hz  AND  mfcc[1]_var > 50  →  "music"
3.  (else)                                                    →  "environmental"
"""

from __future__ import annotations

import numpy as np
import librosa

# ─── Thresholds ───────────────────────────────────────────────────────────────
ZCR_SPEECH_THRESH          = 0.15
CENTROID_SPEECH_THRESH_HZ  = 3_000.0
ROLLOFF_MUSIC_THRESH_HZ    = 6_000.0
MFCC_VAR_MUSIC_THRESH      = 50.0

_N_MFCC     = 13
_HOP_LENGTH = 512
_N_FFT      = 2_048


def classify_domain(p: dict) -> str:
    """Classify the audio domain from a preprocess dict.

    Parameters
    ----------
    p:
        Dict returned by :func:`preprocessor.preprocess`.

    Returns
    -------
    str
        ``"speech"``, ``"music"``, or ``"environmental"``.
    """
    y  = p["audio"]
    sr = p["sr"]

    # ── Feature extraction ───────────────────────────────────────────────────
    # Zero-crossing rate
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=_HOP_LENGTH)
    zcr_mean: float = float(np.mean(zcr))

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=_N_FFT, hop_length=_HOP_LENGTH
    )
    centroid_mean: float = float(np.mean(centroid))

    # Spectral roll-off
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=_N_FFT, hop_length=_HOP_LENGTH
    )
    rolloff_mean: float = float(np.mean(rolloff))

    # MFCC — variance of coefficient #1 (0-indexed)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=_N_MFCC, hop_length=_HOP_LENGTH)
    mfcc1_var: float = float(np.var(mfcc[1]))

    # ── Rules (first-match) ──────────────────────────────────────────────────
    if zcr_mean > ZCR_SPEECH_THRESH and centroid_mean < CENTROID_SPEECH_THRESH_HZ:
        return "speech"

    if rolloff_mean > ROLLOFF_MUSIC_THRESH_HZ and mfcc1_var > MFCC_VAR_MUSIC_THRESH:
        return "music"

    return "environmental"
