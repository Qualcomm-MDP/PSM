"""Per-texel confidence of the photo texture, stored as its alpha.

Confidence describes usable texture evidence, not camera distance: a texel is strong when it
is seen front-on, unobstructed, and the source image resolves it adequately for the atlas.
"""

import numpy as np

OPAQUE, SEE_THROUGH = 255, 200
HIGH_CONFIDENCE = 0.40
SOURCE_PIXELS_PER_TEXEL = 1.5


def resolution_adequacy(source_px_per_m, atlas_texel_m):
    """0--1 adequacy of source resolution for an atlas texel.

    Once the image supplies SOURCE_PIXELS_PER_TEXEL source pixels per output texel, extra
    closeness brings no confidence benefit. This prevents a sharp, front-on distant photo from
    being marked low confidence merely because another camera happened to be closer.
    """
    source_px_per_texel = np.asarray(source_px_per_m, dtype=np.float64) * atlas_texel_m
    return np.clip(source_px_per_texel / SOURCE_PIXELS_PER_TEXEL, 0.0, 1.0)


def clip_confidence_score(confidence_raw, threshold=HIGH_CONFIDENCE, sharpen=1):
    """Encode normalized confidence in [0, 1] as a high or lower confidence label."""
    confidence = np.asarray(confidence_raw, dtype=np.float64)
    return np.where(confidence >= threshold, OPAQUE, SEE_THROUGH).astype(np.uint8)


def confidence_score(cos, clear, source_px_per_m, atlas_texel_m):
    """Label one photo patch from frontality, unobstructed share, and source resolution."""
    confidence = cos * clear * resolution_adequacy(source_px_per_m, atlas_texel_m)
    return clip_confidence_score(confidence)
