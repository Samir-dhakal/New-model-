"""
PRISM — Tier A | Stage 1: Preprocessor
========================================
Loads an audio file and computes the core spectral representations used by
all downstream detectors.

Public API
----------
preprocess(file_path: str | Path) -> dict
    Returns a dict with keys:
        audio       : np.ndarray  — raw waveform (mono, float32)
        sr          : int         — sample rate (22 050 Hz)
        stft_mag    : np.ndarray  — STFT magnitude  (F × T)
        stft_phase  : np.ndarray  — STFT phase      (F × T)
        mel_spec    : np.ndarray  — mel-spectrogram in dB (M × T)
        stft_full   : np.ndarray  — complex STFT    (F × T)
"""

from __future__ import annotations

import numpy as np
import librosa

# ─── Constants ────────────────────────────────────────────────────────────────
SR          = 22_050   # target sample rate
DURATION    = 30.0     # maximum audio length (seconds)
N_FFT       = 2_048
HOP_LENGTH  = 512
N_MELS      = 128
FMIN        = 20
FMAX        = 8_000


def preprocess(file_path: str) -> dict:
    """Load *file_path* and return all spectral representations.

    Parameters
    ----------
    file_path:
        Path to any audio format supported by librosa (wav, mp3, flac, ogg …).

    Returns
    -------
    dict
        ``audio``      – mono waveform, float32, shape (N,)
        ``sr``         – sample rate (22 050)
        ``stft_full``  – complex STFT, shape (N_FFT//2+1, T)
        ``stft_mag``   – STFT magnitude, shape (N_FFT//2+1, T)
        ``stft_phase`` – STFT phase in radians, shape (N_FFT//2+1, T)
        ``mel_spec``   – mel-spectrogram in dB, shape (N_MELS, T)
    """
    # Load & normalise --------------------------------------------------------
    y, sr = librosa.load(file_path, sr=SR, mono=True, duration=DURATION)

    if len(y) == 0:
        raise ValueError(f"Audio file appears to be empty: {file_path}")

    # STFT --------------------------------------------------------------------
    D: np.ndarray = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag   = np.abs(D)
    phase = np.angle(D)

    # Mel-spectrogram (dB) ----------------------------------------------------
    mel_power = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
    )
    mel_db = librosa.power_to_db(mel_power, ref=np.max)

    return {
        "audio":      y,
        "sr":         sr,
        "stft_full":  D,
        "stft_mag":   mag,
        "stft_phase": phase,
        "mel_spec":   mel_db,
        "file_path":  str(file_path),
    }
