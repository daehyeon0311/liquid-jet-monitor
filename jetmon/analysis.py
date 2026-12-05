"""Liquid-jet image analysis: position, width, and their spectra.

Everything here is plain NumPy so it can be tested without a camera or a GUI.

Conventions
-----------
* Frames are 2-D ``uint8``/float arrays (grayscale), shape ``(rows, cols)``.
* The jet is assumed to run along one image axis. With ``axis="vertical"`` the
  jet flows top-to-bottom, so its *position* is a column coordinate and the
  *along-jet* coordinate is the row index.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


# ---------------------------------------------------------------- profiles
def to_gray(frame: np.ndarray) -> np.ndarray:
    """Return a float32 grayscale image from a gray or BGR/RGB frame."""
    a = np.asarray(frame)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    return a.astype(np.float32, copy=False)


def subtract_background(frame: np.ndarray, background: Optional[np.ndarray]) -> np.ndarray:
    """Absolute difference to a stored background frame (or the frame itself)."""
    g = to_gray(frame)
    if background is None:
        return g
    return np.abs(g - to_gray(background))


def _signal(profile: np.ndarray, dark_jet: bool) -> np.ndarray:
    """Turn a 1-D profile into a non-negative 'how much jet is here' weight."""
    p = np.asarray(profile, dtype=np.float64)
    if dark_jet:                       # shadowgraph: jet is darker than the backlight
        p = p.max() - p
    p = p - np.median(p)               # remove the flat baseline
    return np.clip(p, 0.0, None)


def centroid(profile: np.ndarray, dark_jet: bool = False) -> float:
    """Intensity-weighted centre of a 1-D profile in pixels (NaN if empty)."""
    w = _signal(profile, dark_jet)
    s = w.sum()
    if s <= 0:
        return float("nan")
    return float((w * np.arange(w.size)).sum() / s)


def fwhm(profile: np.ndarray, dark_jet: bool = False) -> float:
    """Full width at half maximum in pixels, with linear edge interpolation."""
    w = _signal(profile, dark_jet)
    if w.max() <= 0:
        return float("nan")
    half = w.max() / 2.0
    above = np.flatnonzero(w >= half)
    i0, i1 = above[0], above[-1]

    def edge(a: int, b: int) -> float:          # crossing between samples a and b
        ya, yb = w[a] - half, w[b] - half
        return a + (ya / (ya - yb)) * (b - a) if ya != yb else float(a)

    left = edge(i0 - 1, i0) if i0 > 0 else float(i0)
    right = edge(i1, i1 + 1) if i1 < w.size - 1 else float(i1)
    return float(right - left)


@dataclass
class FrameMeasurement:
    position_px: float          # jet centre across the jet
    width_px: float             # jet FWHM across the jet
    cross_profile: np.ndarray   # mean intensity across the jet
    along_positions: np.ndarray # jet centre for every row along the jet


def measure(frame: np.ndarray, background: Optional[np.ndarray] = None,
            axis: str = "vertical", dark_jet: bool = False,
            roi: Optional[tuple[int, int, int, int]] = None) -> FrameMeasurement:
    """Measure one frame.

    ``roi`` is ``(x0, y0, x1, y1)`` in pixels, applied before anything else.
    """
    img = subtract_background(frame, background)
    if roi is not None:
        x0, y0, x1, y1 = roi
        img = img[y0:y1, x0:x1]
    if axis == "horizontal":
        img = img.T
    elif axis != "vertical":
        raise ValueError("axis must be 'vertical' or 'horizontal'")

    cross = img.mean(axis=0)                       # profile across the jet
    return FrameMeasurement(centroid(cross, dark_jet), fwhm(cross, dark_jet), cross,
                            row_centroids(img, dark_jet))


def row_centroids(img: np.ndarray, dark_jet: bool = False) -> np.ndarray:
    """Jet centre in every row (vectorised version of :func:`centroid`)."""
    p = np.asarray(img, dtype=np.float32)
    if dark_jet:
        p = p.max(axis=1, keepdims=True) - p
    p = np.clip(p - np.median(p, axis=1, keepdims=True), 0.0, None)
    s = p.sum(axis=1)
    c = p @ np.arange(p.shape[1], dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, c / s, np.nan).astype(np.float64)


# ---------------------------------------------------------------- spectra
def amplitude_spectrum(signal: np.ndarray, sample_rate: float,
                       power: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """One-sided spectrum with mean removal and a Hann window.

    The amplitude is scaled so a pure sine of amplitude ``A`` peaks at ``A``.
    NaNs (frames where no jet was found) are filled by linear interpolation.
    """
    x = np.asarray(signal, dtype=np.float64)
    n = x.size
    if n < 4:
        return np.zeros(0), np.zeros(0)
    good = np.isfinite(x)
    if not good.all():
        if good.sum() < 2:
            return np.zeros(0), np.zeros(0)
        idx = np.arange(n)
        x = np.interp(idx, idx[good], x[good])
    x = x - x.mean()
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(x * win)) * 2.0 / win.sum()
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    if power:
        spec = spec ** 2 / 2.0               # mean-square per bin
    return freqs, spec


def peak(freqs: np.ndarray, spec: np.ndarray, fmin: float = 0.0) -> tuple[float, float]:
    """Highest bin above ``fmin`` (skips DC); returns (frequency, value)."""
    if freqs.size == 0:
        return float("nan"), float("nan")
    m = freqs > max(fmin, 0.0)
    if not m.any():
        return float("nan"), float("nan")
    i = np.argmax(np.where(m, spec, -np.inf))
    return float(freqs[i]), float(spec[i])


# ---------------------------------------------------------------- history
class PositionHistory:
    """Rolling, timestamped record of jet position and width.

    Camera frame intervals are never perfectly regular, so the stored samples
    are resampled onto a uniform time grid before the FFT. The sample rate is
    taken from the real timestamps instead of an assumed frame rate.
    """

    def __init__(self, seconds: float = 3.0, max_samples: int = 20000):
        self.seconds = seconds
        self.t: deque[float] = deque(maxlen=max_samples)
        self.pos: deque[float] = deque(maxlen=max_samples)
        self.width: deque[float] = deque(maxlen=max_samples)

    def add(self, t: float, position: float, width: float) -> None:
        self.t.append(t)
        self.pos.append(position)
        self.width.append(width)
        while self.t and self.t[-1] - self.t[0] > self.seconds:
            self.t.popleft(); self.pos.popleft(); self.width.popleft()

    def clear(self) -> None:
        self.t.clear(); self.pos.clear(); self.width.clear()

    def __len__(self) -> int:
        return len(self.t)

    def rate(self) -> float:
        """Mean sample rate in Hz from the stored timestamps."""
        if len(self.t) < 2:
            return 0.0
        span = self.t[-1] - self.t[0]
        return (len(self.t) - 1) / span if span > 0 else 0.0

    def uniform(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """(t, position, width, rate) on a uniform grid spanning the history."""
        fs = self.rate()
        if fs <= 0:
            z = np.zeros(0)
            return z, z, z, 0.0
        t = np.asarray(self.t)
        grid = np.arange(t[0], t[-1], 1.0 / fs)
        out = []
        for series in (self.pos, self.width):
            y = np.asarray(series, dtype=np.float64)
            ok = np.isfinite(y)
            out.append(np.interp(grid, t[ok], y[ok]) if ok.sum() >= 2 else np.full(grid.size, np.nan))
        return grid - grid[0], out[0], out[1], fs

    def jitter_rms(self) -> float:
        """Standard deviation of the stored positions (pixels)."""
        y = np.asarray(self.pos, dtype=np.float64)
        y = y[np.isfinite(y)]
        return float(y.std()) if y.size > 1 else float("nan")
