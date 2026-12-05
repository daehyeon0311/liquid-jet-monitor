"""Frame sources: a synthetic jet, any OpenCV camera, and Allied Vision (Vimba X).

Every source implements ``open()``, ``read() -> (timestamp_s, frame) | None``
and ``close()``. ``read()`` blocks until a frame is available or a short
timeout passes. Camera-specific settings are optional methods.
"""
from __future__ import annotations

import queue
import time
from typing import Optional

import numpy as np


class FrameSource:
    name = "source"

    def open(self) -> None: ...
    def read(self) -> Optional[tuple[float, np.ndarray]]: raise NotImplementedError
    def close(self) -> None: ...

    # optional camera controls
    def get_exposure_us(self) -> Optional[float]: return None
    def set_exposure_us(self, value: float) -> None: raise NotImplementedError
    def get_gain(self) -> Optional[float]: return None
    def set_gain(self, value: float) -> None: raise NotImplementedError


# ------------------------------------------------------------- simulator
class SimulatedJet(FrameSource):
    """A vertical liquid jet that wobbles sideways and carries surface ripples.

    Useful for demonstrations, screenshots and tests: the true wobble
    frequency, amplitude and ripple wavelength are known.
    """
    name = "simulator"

    def __init__(self, width: int = 640, height: int = 480, fps: float = 100.0,
                 jet_fwhm_px: float = 24.0, wobble_hz: float = 23.0,
                 wobble_amp_px: float = 3.0, ripple_wavelength_px: float = 60.0,
                 ripple_amp_px: float = 1.5, ripple_speed_px_s: float = 3000.0,
                 noise: float = 4.0, dark_jet: bool = False, realtime: bool = True,
                 seed: Optional[int] = 0):
        self.w, self.h, self.fps = width, height, fps
        self.sigma = jet_fwhm_px / 2.3548
        self.wobble_hz, self.wobble_amp = wobble_hz, wobble_amp_px
        self.k = 2 * np.pi / ripple_wavelength_px
        self.ripple_amp, self.ripple_speed = ripple_amp_px, ripple_speed_px_s
        self.noise, self.dark_jet, self.realtime = noise, dark_jet, realtime
        self.rng = np.random.default_rng(seed)
        self.n = 0
        self._t0 = 0.0
        self._x = np.arange(width, dtype=np.float32)
        self._y = np.arange(height, dtype=np.float32)[:, None]
        # a small bank of noise frames, offset per frame, keeps generation cheap
        self._noise = self.rng.normal(0, noise, (8, height, width)).astype(np.float32)

    def open(self) -> None:
        self.n = 0
        self._t0 = time.perf_counter()

    def frame_at(self, t: float) -> np.ndarray:
        cx = (self.w / 2 + self.wobble_amp * np.sin(2 * np.pi * self.wobble_hz * t)
              + self.ripple_amp * np.sin(self.k * (self._y - self.ripple_speed * t)))
        jet = np.exp(-0.5 * ((self._x - cx) / self.sigma) ** 2)       # (rows, cols)
        img = (220 * (1 - jet) + 20) if self.dark_jet else (20 + 200 * jet)
        k = int(self.rng.integers(len(self._noise)))
        shift = int(self.rng.integers(self.w))
        img = img + np.roll(self._noise[k], shift, axis=1)
        return np.clip(img, 0, 255).astype(np.uint8)

    def read(self) -> Optional[tuple[float, np.ndarray]]:
        t = self.n / self.fps
        if self.realtime:
            delay = self._t0 + t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        self.n += 1
        return t, self.frame_at(t)


# ------------------------------------------------------------- OpenCV
class OpenCVCamera(FrameSource):
    """Any camera OpenCV can open (USB webcam, many machine-vision cameras)."""
    name = "opencv"

    def __init__(self, index: int = 0):
        self.index = index
        self.cap = None
        self._t0 = 0.0

    def open(self) -> None:
        import cv2
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError(f"OpenCV could not open camera {self.index}")
        self._t0 = time.perf_counter()

    def read(self) -> Optional[tuple[float, np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok:
            return None
        return time.perf_counter() - self._t0, frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


# ------------------------------------------------------------- Vimba X
class VimbaCamera(FrameSource):
    """Allied Vision camera through the official ``vmbpy`` (Vimba X) API.

    Frames arrive on the SDK's own thread; they are copied into a small queue
    and the oldest frame is dropped if the analysis falls behind, so the
    camera is never stalled.
    """
    name = "vimba"

    def __init__(self, camera_id: Optional[str] = None, full_frame: bool = True):
        self.camera_id, self.full_frame = camera_id, full_frame
        self.q: queue.Queue = queue.Queue(maxsize=8)
        self.vmb = self.cam = None
        self._t0 = 0.0

    def open(self) -> None:
        import vmbpy
        self._vmbpy = vmbpy
        self.vmb = vmbpy.VmbSystem.get_instance()
        self.vmb.__enter__()
        cams = self.vmb.get_all_cameras()
        if not cams:
            self.vmb.__exit__(None, None, None)
            raise RuntimeError("No Allied Vision camera detected")
        self.cam = next((c for c in cams if c.get_id() == self.camera_id), cams[0]) \
            if self.camera_id else cams[0]
        self.cam.__enter__()
        fmts = self.cam.get_pixel_formats()
        mono = vmbpy.PixelFormat.Mono8
        self.cam.set_pixel_format(mono if mono in fmts else vmbpy.PixelFormat.Bgr8)
        if self.full_frame:
            for feat, off in ((self.cam.Width, self.cam.OffsetX), (self.cam.Height, self.cam.OffsetY)):
                try:
                    off.set(0)
                    feat.set(feat.get_range()[1])
                except Exception:
                    pass
        self._t0 = time.perf_counter()
        self.cam.start_streaming(self._on_frame)

    def _on_frame(self, cam, stream, frame) -> None:
        try:
            if frame.get_status() == self._vmbpy.FrameStatus.Complete:
                img = frame.as_numpy_ndarray().squeeze().copy()
                item = (time.perf_counter() - self._t0, img)
                try:
                    self.q.put_nowait(item)
                except queue.Full:
                    self.q.get_nowait()
                    self.q.put_nowait(item)
        finally:
            cam.queue_frame(frame)

    def read(self) -> Optional[tuple[float, np.ndarray]]:
        try:
            return self.q.get(timeout=0.5)
        except queue.Empty:
            return None

    def close(self) -> None:
        try:
            if self.cam is not None:
                self.cam.stop_streaming()
                self.cam.__exit__(None, None, None)
        finally:
            if self.vmb is not None:
                self.vmb.__exit__(None, None, None)

    def get_exposure_us(self) -> Optional[float]:
        try:
            return float(self.cam.ExposureTime.get())
        except Exception:
            return None

    def set_exposure_us(self, value: float) -> None:
        self.cam.ExposureTime.set(value)

    def get_gain(self) -> Optional[float]:
        try:
            return float(self.cam.Gain.get())
        except Exception:
            return None

    def set_gain(self, value: float) -> None:
        self.cam.Gain.set(value)


def make_source(kind: str, **kw) -> FrameSource:
    kind = kind.lower()
    if kind in ("sim", "simulator"):
        return SimulatedJet(**kw)
    if kind in ("opencv", "webcam"):
        return OpenCVCamera(**kw)
    if kind in ("vimba", "alliedvision", "avt"):
        return VimbaCamera(**kw)
    raise ValueError(f"unknown source '{kind}' (use sim, opencv or vimba)")
