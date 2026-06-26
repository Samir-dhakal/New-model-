"""
PRISM — Tier A | Stage 4: Domain-Weighted Score Aggregator
===========================================================
Fuses the three detector scores into a single synthetic-probability score
using domain-specific weights.

Public API
----------
aggregate_scores(vocoder_s, gan_s, diffusion_s, domain) -> tuple[float, list[str]]
    Returns (final_score, flags).
"""

from __future__ import annotations

# ─── Domain weight table ──────────────────────────────────────────────────────
_WEIGHTS: dict[str, dict[str, float]] = {
    "speech":        {"vocoder": 0.55, "gan": 0.25, "diffusion": 0.20},
    "music":         {"vocoder": 0.20, "gan": 0.50, "diffusion": 0.30},
    "environmental": {"vocoder": 0.15, "gan": 0.30, "diffusion": 0.55},
}

# ─── Flag triggers ────────────────────────────────────────────────────────────
_ARTIFACT_THRESHOLD = 0.6
_UNCERTAIN_LOW      = 0.35
_UNCERTAIN_HIGH     = 0.55


def aggregate_scores(
    vocoder_s: float,
    gan_s: float,
    diffusion_s: float,
    domain: str,
) -> tuple[float, list[str]]:
    """Compute the weighted final score and determine which flags are raised.

    Parameters
    ----------
    vocoder_s:
        Score from :func:`detectors.vocoder_score` ∈ [0, 1].
    gan_s:
        Score from :func:`detectors.gan_score` ∈ [0, 1].
    diffusion_s:
        Score from :func:`detectors.diffusion_score` ∈ [0, 1].
    domain:
        Domain string from the classifier.

    Returns
    -------
    tuple[float, list[str]]
        ``(final_score, flags)``
        *final_score* is clamped to [0.0, 1.0].
        *flags* is a list of triggered artifact name strings.
    """
    weights = _WEIGHTS.get(domain, _WEIGHTS["environmental"])

    final_score = (
        weights["vocoder"]   * vocoder_s
        + weights["gan"]     * gan_s
        + weights["diffusion"] * diffusion_s
    )
    final_score = float(max(0.0, min(1.0, final_score)))

    # ── Flag detection ───────────────────────────────────────────────────────
    flags: list[str] = []

    if vocoder_s > _ARTIFACT_THRESHOLD:
        flags.append("vocoder_artifact")
    if gan_s > _ARTIFACT_THRESHOLD:
        flags.append("gan_artifact")
    if diffusion_s > _ARTIFACT_THRESHOLD:
        flags.append("diffusion_artifact")
    if _UNCERTAIN_LOW < final_score < _UNCERTAIN_HIGH:
        flags.append("uncertain")

    return final_score, flags
