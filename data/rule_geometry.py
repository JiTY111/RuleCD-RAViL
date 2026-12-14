"""Build R_topo + R_metric (2-channel rule field) from a binary mask image."""

from __future__ import annotations

import numpy as np


def _distance_transform_opencv(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    m = m.astype(np.uint8)
    di = cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float32)
    do = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    return di, do


def _distance_transform_scipy(mb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import distance_transform_edt

    u = mb.astype(np.uint8)
    # Per-pixel symmetric distance to nearest opposite label (boundary distance).
    d0 = distance_transform_edt(1 - u).astype(np.float32)
    d1 = distance_transform_edt(u).astype(np.float32)
    return d0, d1


def build_rule_field_planes(
    mask_hw: np.ndarray,
    *,
    metric_mode: str = "distance",
    gaussian_sigma: float = 12.0,
    backend: str = "opencv",
) -> np.ndarray:
    """From binary mask [H,W] float or uint8, return [2, H, W] float32.

    Channel 0 — R_topo: foreground mask in [0, 1].
    Channel 1 — R_metric: normalized distance-to-boundary field in [0, 1], or
        Gaussian decay exp(-(d/sigma)^2) if metric_mode == \"gaussian\".

    Empty mask yields zeros for both channels.
    """
    m = (mask_hw > 0.5).astype(np.float32)
    H, W = m.shape
    topo = m.astype(np.float32)

    if float(m.max()) < 0.5:
        return np.zeros((2, H, W), dtype=np.float32)

    mb = (m > 0.5).astype(np.uint8)
    if backend == "opencv":
        di, do = _distance_transform_opencv(mb)
        d = di + do
    elif backend == "scipy":
        d = sum(_distance_transform_scipy(mb))
    else:
        raise ValueError(f"Unknown distance backend: {backend}")
    d_max = float(d.max()) + 1e-6
    d_norm = d / d_max

    if metric_mode == "gaussian":
        sigma = max(gaussian_sigma, 1e-3)
        # d is in pixel units before norm; use raw d for Gaussian
        metric = np.exp(-((d / sigma) ** 2)).astype(np.float32)
    else:
        metric = d_norm.astype(np.float32)

    return np.stack([topo, metric], axis=0)
