"""
PRISM — Tier A | Stage 3: Artifact Detectors
==============================================
Three parallel heuristic detectors, each returning a float in [0, 1].
Higher score = more likely synthetic.

Public API
----------
vocoder_score(p: dict, domain: str) -> float
    Targets HiFi-GAN, WaveGlow, WaveNet-style vocoders.

gan_score(p: dict) -> float
    Targets MelGAN, EnCodec, GAN-based music synthesisers.

diffusion_score(p: dict) -> float
    Targets AudioLDM, Stable Audio, diffusion-based synthesisers.
"""

from __future__ import annotations

import numpy as np
import librosa

# ─── Shared constants ────────────────────────────────────────────────────────
_SR         = 22_050
_N_FFT      = 2_048
_HOP_LENGTH = 512

# ─── Empirical normalisation thresholds ──────────────────────────────────────
_BANDING_VAR_THRESHOLD    = 3.0    # dB variance between adjacent mel bands
_PHASE_INCOH_THRESHOLD    = 0.8    # rad/s
_NOISE_FLOOR_VAR_THRESH   = 0.5    # energy variance for diffusion floor test
_ENERGY_COV_REAL_MIN      = 0.4    # real audio CoV lower bound
_ENERGY_COV_SYNTH_MAX     = 0.2    # diffusion CoV upper bound


# ═══════════════════════════════════════════════════════════════════════════════
#  DETECTOR A — Vocoder
# ═══════════════════════════════════════════════════════════════════════════════

def vocoder_score(p: dict, domain: str) -> float:
    """Detect vocoder (HiFi-GAN / WaveGlow / WaveNet) artifacts.

    Parameters
    ----------
    p:
        Preprocess dict.
    domain:
        Domain string from the classifier ("speech" | "music" | "environmental").

    Returns
    -------
    float
        Synthetic probability in [0, 1].
    """
    banding = _spectral_banding_index(p)

    if domain == "speech":
        formant = _formant_smoothness(p)
        score   = 0.4 * banding + 0.6 * formant
    else:
        score = banding

    return float(np.clip(score, 0.0, 1.0))


def _spectral_banding_index(p: dict) -> float:
    """Measure regular variance between adjacent mel-band means (dB).

    Vocoders tend to produce unnaturally smooth mel bands with a regular
    'staircase' pattern — this shows up as high, periodic variance in the
    row-wise differences.
    """
    mel_db: np.ndarray = p["mel_spec"]          # (N_MELS, T)
    band_means = mel_db.mean(axis=1)            # (N_MELS,)
    diffs      = np.diff(band_means)            # (N_MELS-1,)
    variance   = float(np.var(diffs))
    return float(np.clip(variance / _BANDING_VAR_THRESHOLD, 0.0, 1.0))


def _formant_smoothness(p: dict) -> float:
    """LPC-based formant trajectory smoothness (speech only).

    Real speech has large frame-to-frame formant deltas (std > 40 Hz).
    Vocoders produce over-smooth formant tracks (std < 20 Hz).

    Score = max(0, (40 - delta_std) / 40)
    """
    y  = p["audio"]
    sr = p["sr"]

    frame_length  = int(0.025 * sr)   # 25 ms
    hop           = _HOP_LENGTH
    lpc_order     = 12

    # Collect first-formant estimates across frames
    formant_tracks: list[list[float]] = [[], [], []]

    for start in range(0, len(y) - frame_length, hop):
        frame = y[start : start + frame_length]
        frame = frame * np.hanning(len(frame))  # window

        try:
            lpc_coeffs = librosa.lpc(frame, order=lpc_order)
        except Exception:
            continue

        # Roots of the LPC polynomial → resonant frequencies
        roots = np.roots(lpc_coeffs)
        # Keep roots in upper half of z-plane (positive imaginary part)
        roots = roots[np.imag(roots) >= 0]
        angles = np.angle(roots)
        freqs  = sorted(angles * (sr / (2 * np.pi)))
        freqs  = [f for f in freqs if 200 < f < 4000]

        for i in range(3):
            if i < len(freqs):
                formant_tracks[i].append(freqs[i])

    if not formant_tracks[0]:
        # Fallback: cannot compute formants → assume vocoder
        return 0.7

    delta_stds: list[float] = []
    for track in formant_tracks:
        if len(track) > 1:
            deltas = np.diff(track)
            delta_stds.append(float(np.std(deltas)))

    if not delta_stds:
        return 0.7

    mean_delta_std = float(np.mean(delta_stds))
    score = max(0.0, (40.0 - mean_delta_std) / 40.0)
    return float(np.clip(score, 0.0, 1.0))


# ═══════════════════════════════════════════════════════════════════════════════
#  DETECTOR B — GAN
# ═══════════════════════════════════════════════════════════════════════════════

def gan_score(p: dict) -> float:
    """Detect GAN (MelGAN / EnCodec) artifacts.

    Parameters
    ----------
    p:
        Preprocess dict.

    Returns
    -------
    float
        Synthetic probability in [0, 1].
    """
    checkerboard = _hf_checkerboard(p)
    phase_incoh  = _phase_incoherence(p)
    score        = 0.5 * checkerboard + 0.5 * phase_incoh
    return float(np.clip(score, 0.0, 1.0))


def _hf_checkerboard(p: dict) -> float:
    """Detect regular high-frequency checkerboard patterns (GAN upsampling).

    GAN vocoders that upsample in frequency domain leave aliasing artefacts
    visible as repeated bursts at short lag intervals in the autocorrelation
    of the high-frequency STFT subband.
    """
    mag: np.ndarray = p["stft_mag"]    # (F, T)
    sr  = p["sr"]

    # Frequency bin corresponding to ~8 kHz
    hf_bin = int(8_000 / (sr / 2) * (mag.shape[0] - 1))
    hf_bin = max(hf_bin, 1)

    hf_subband = mag[hf_bin:, :]       # (F_hf, T)

    if hf_subband.size == 0:
        return 0.0

    # Energy across frequency bins → 1-D time series
    hf_energy = hf_subband.mean(axis=0)   # (T,)
    hf_energy -= hf_energy.mean()

    # 1-D autocorrelation
    if len(hf_energy) < 6:
        return 0.0

    n  = len(hf_energy)
    ac = np.correlate(hf_energy, hf_energy, mode="full")
    ac = ac[n - 1:]                   # positive lags
    ac = ac / (ac[0] + 1e-10)        # normalise

    # Peaks at lags 1–4 are the checkerboard signature
    peak = float(np.max(np.abs(ac[1:5])))
    return float(np.clip(peak, 0.0, 1.0))


def _phase_incoherence(p: dict) -> float:
    """Measure deviation of instantaneous frequency from harmonic prediction.

    Real audio: harmonic structure means IF ≈ linear ramp per frequency bin.
    GAN synthesis introduces phase discontinuities → high deviation.
    """
    D: np.ndarray = p["stft_full"]      # complex (F, T)

    # Instantaneous frequency via finite differences on unwrapped phase
    phase_unwrapped = np.unwrap(np.angle(D), axis=1)
    IF = np.diff(phase_unwrapped, axis=1)   # (F, T-1)

    # Expected IF: linear ramp across frequency bins (same for every frame)
    n_bins = IF.shape[0]
    expected = np.linspace(0, np.pi, n_bins)[:, np.newaxis]

    deviation = np.std(IF - expected, axis=0)   # (T-1,) per-frame
    mean_dev  = float(np.mean(deviation))
    return float(np.clip(mean_dev / _PHASE_INCOH_THRESHOLD, 0.0, 1.0))


# ═══════════════════════════════════════════════════════════════════════════════
#  DETECTOR C — Diffusion
# ═══════════════════════════════════════════════════════════════════════════════

def diffusion_score(p: dict) -> float:
    """Detect diffusion-model (AudioLDM / Stable Audio) artifacts.

    Parameters
    ----------
    p:
        Preprocess dict.

    Returns
    -------
    float
        Synthetic probability in [0, 1].
    """
    flat_noise  = _flat_noise_floor(p)
    energy_cons = _energy_consistency(p)
    score       = 0.5 * flat_noise + 0.5 * energy_cons
    return float(np.clip(score, 0.0, 1.0))


def _flat_noise_floor(p: dict) -> float:
    """Detect unnaturally flat noise floor in the lowest mel bands.

    Diffusion models tend to generate very consistent background noise,
    unlike real recordings where the noise floor fluctuates with room
    acoustics and microphone noise.
    """
    mel_db: np.ndarray = p["mel_spec"]   # (N_MELS, T)

    # Lowest 10 mel bands
    n_low = min(10, mel_db.shape[0])
    low_bands = mel_db[:n_low, :]        # (10, T)

    # Noise floor estimate = median energy per frame across low bands
    noise_floor = np.median(low_bands, axis=0)   # (T,)
    variance    = float(np.var(noise_floor))

    score = max(0.0, 1.0 - variance / _NOISE_FLOOR_VAR_THRESH)
    return float(np.clip(score, 0.0, 1.0))


def _energy_consistency(p: dict) -> float:
    """Detect over-smooth RMS energy envelope (diffusion signature).

    Real recordings have highly variable energy (CoV > 0.4).
    Diffusion models tend to produce unnaturally steady output (CoV < 0.2).

    Score = max(0, (0.4 - CoV) / 0.4)
    """
    y  = p["audio"]
    sr = p["sr"]

    window_samples = int(0.100 * sr)   # 100 ms windows
    hop            = window_samples    # non-overlapping

    rms_values: list[float] = []
    for start in range(0, len(y) - window_samples + 1, hop):
        frame = y[start : start + window_samples]
        rms_values.append(float(np.sqrt(np.mean(frame ** 2))))

    if len(rms_values) < 2:
        return 0.0

    rms_arr = np.array(rms_values)
    mean    = float(np.mean(rms_arr))
    if mean < 1e-10:
        return 0.0

    cov   = float(np.std(rms_arr) / mean)
    score = max(0.0, (_ENERGY_COV_REAL_MIN - cov) / _ENERGY_COV_REAL_MIN)
    return float(np.clip(score, 0.0, 1.0))
