"""Qt dashboard: live image, jet position/width, temporal and along-jet spectra."""
from __future__ import annotations

import csv
import threading
import time
from typing import Optional

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                             QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QMainWindow, QPushButton, QSplitter, QVBoxLayout, QWidget)

from . import analysis as A
from .sources import FrameSource


class Acquisition:
    """Reads frames on a worker thread and measures every one of them.

    The GUI only redraws at ~10 Hz, but the position history is filled at the
    full camera rate, so the temporal spectrum reaches the camera's Nyquist
    frequency rather than the redraw rate.
    """

    def __init__(self, source: FrameSource, history: A.PositionHistory):
        self.source, self.history = source, history
        self.lock = threading.Lock()
        self.background: Optional[np.ndarray] = None
        self.use_background = False
        self.grab_background = False
        self.axis, self.dark_jet = "vertical", False
        self.latest_frame: Optional[np.ndarray] = None
        self.latest: Optional[A.FrameMeasurement] = None
        self.frames = 0
        self.error: Optional[str] = None
        self._run = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.source.open()
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.source.close()

    def _loop(self) -> None:
        while self._run:
            try:
                item = self.source.read()
                if item is None:
                    continue
                t, frame = item
                if self.grab_background:
                    self.background, self.grab_background = A.to_gray(frame).copy(), False
                bg = self.background if self.use_background else None
                m = A.measure(frame, bg, axis=self.axis, dark_jet=self.dark_jet)
                with self.lock:
                    self.history.add(t, m.position_px, m.width_px)
                    self.latest_frame, self.latest = frame, m
                    self.frames += 1
            except Exception as e:                      # keep the GUI alive, show the error
                self.error = f"{type(e).__name__}: {e}"
                time.sleep(0.2)


class JetMonitor(QMainWindow):
    def __init__(self, source: FrameSource, seconds: float = 3.0, px_um: float = 0.0):
        super().__init__()
        self.setWindowTitle(f"Liquid jet monitor — {source.name}")
        self.resize(1400, 900)
        self.history = A.PositionHistory(seconds)
        self.acq = Acquisition(source, self.history)
        self.px_um = px_um
        self._last_frames, self._last_t = 0, time.perf_counter()
        self._build_ui(source)
        self.acq.start()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)

    # ------------------------------------------------------------ layout
    def _build_ui(self, source: FrameSource) -> None:
        root = QWidget(); self.setCentralWidget(root)
        vbox = QVBoxLayout(root)
        top = QSplitter(Qt.Horizontal)

        self.img_fig = Figure(figsize=(7, 5))
        self.ax_img = self.img_fig.add_subplot(111)
        self.ax_img.set_axis_off()
        self.im = self.ax_img.imshow(np.zeros((10, 10)), cmap="gray", vmin=0, vmax=255)
        self.trace, = self.ax_img.plot([], [], color="#ff3b30", lw=1.2)
        self.img_fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
        top.addWidget(FigureCanvas(self.img_fig))

        panel = QWidget(); pv = QVBoxLayout(panel)
        cam = QGroupBox("Camera"); cf = QFormLayout(cam)
        self.fps_label = QLabel("–")
        cf.addRow("Frame rate", self.fps_label)
        self.exp_edit, self.gain_edit = QLineEdit(), QLineEdit()
        exp, gain = source.get_exposure_us(), source.get_gain()
        for edit, val, setter in ((self.exp_edit, exp, source.set_exposure_us),
                                  (self.gain_edit, gain, source.set_gain)):
            edit.setEnabled(val is not None)
            edit.setText("" if val is None else f"{val:g}")
            edit.returnPressed.connect(lambda e=edit, s=setter: self._apply(e, s))
        cf.addRow("Exposure (µs)", self.exp_edit)
        cf.addRow("Gain", self.gain_edit)
        pv.addWidget(cam)

        an = QGroupBox("Analysis"); af = QFormLayout(an)
        self.axis_combo = QComboBox(); self.axis_combo.addItems(["vertical", "horizontal"])
        self.axis_combo.currentTextChanged.connect(lambda v: setattr(self.acq, "axis", v))
        af.addRow("Jet direction", self.axis_combo)
        self.dark_chk = QCheckBox("Dark jet on bright background")
        self.dark_chk.toggled.connect(lambda v: setattr(self.acq, "dark_jet", v))
        af.addRow(self.dark_chk)
        bg_row = QHBoxLayout()
        for text, fn in (("Capture BG", self._grab_bg), ("Clear BG", self._clear_bg)):
            b = QPushButton(text); b.clicked.connect(fn); bg_row.addWidget(b)
        af.addRow(bg_row)
        self.bg_chk = QCheckBox("Subtract background")
        self.bg_chk.toggled.connect(lambda v: setattr(self.acq, "use_background", v))
        af.addRow(self.bg_chk)
        self.win_spin = QDoubleSpinBox(); self.win_spin.setRange(0.5, 60); self.win_spin.setValue(self.history.seconds)
        self.win_spin.setSuffix(" s"); self.win_spin.valueChanged.connect(lambda v: setattr(self.history, "seconds", v))
        af.addRow("History", self.win_spin)
        self.px_spin = QDoubleSpinBox(); self.px_spin.setRange(0, 1000); self.px_spin.setDecimals(3)
        self.px_spin.setValue(self.px_um); self.px_spin.setSuffix(" µm/px")
        self.px_spin.setSpecialValueText("pixels")
        self.px_spin.valueChanged.connect(lambda v: setattr(self, "px_um", v))
        af.addRow("Scale", self.px_spin)
        self.log_chk = QCheckBox("Log scale spectra")
        af.addRow(self.log_chk)
        pv.addWidget(an)

        rd = QGroupBox("Readout"); rf = QFormLayout(rd)
        self.lbl = {k: QLabel("–") for k in ("pos", "width", "jitter", "peak", "ripple")}
        for k, text in (("pos", "Position"), ("width", "Width (FWHM)"), ("jitter", "Jitter (RMS)"),
                        ("peak", "Wobble peak"), ("ripple", "Ripple wavelength")):
            self.lbl[k].setTextInteractionFlags(Qt.TextSelectableByMouse)
            rf.addRow(text, self.lbl[k])
        pv.addWidget(rd)
        save = QPushButton("Save history (CSV)"); save.clicked.connect(self._save_csv)
        pv.addWidget(save)
        self.status = QLabel(""); self.status.setWordWrap(True)
        pv.addWidget(self.status); pv.addStretch(1)
        top.addWidget(panel)
        top.setSizes([950, 400])
        vbox.addWidget(top, stretch=3)

        self.plot_fig = Figure(figsize=(12, 3))
        self.ax_t, self.ax_f, self.ax_k = self.plot_fig.subplots(1, 3)
        self.plot_fig.subplots_adjust(left=0.05, right=0.99, bottom=0.2, top=0.88, wspace=0.28)
        self.plot_canvas = FigureCanvas(self.plot_fig)
        vbox.addWidget(self.plot_canvas, stretch=2)

    # ------------------------------------------------------------ actions
    def _apply(self, edit: QLineEdit, setter) -> None:
        try:
            setter(float(edit.text()))
            self.status.setText(f"Set {edit.text()}")
        except Exception as e:
            self.status.setText(f"Could not set value: {e}")

    def _grab_bg(self) -> None:
        self.acq.grab_background = True
        self.status.setText("Background will be taken from the next frame (stop the jet first).")

    def _clear_bg(self) -> None:
        self.acq.background = None
        self.bg_chk.setChecked(False)
        self.status.setText("Background cleared.")

    def _save_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save history", "jet_history.csv", "CSV (*.csv)")
        if not path:
            return
        with self.acq.lock:
            rows = list(zip(self.history.t, self.history.pos, self.history.width))
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "position_px", "width_px"])
            w.writerows(rows)
        self.status.setText(f"Saved {len(rows)} samples to {path}")

    def _len(self, px: float) -> str:
        if not np.isfinite(px):
            return "–"
        return f"{px * self.px_um:.2f} µm" if self.px_um > 0 else f"{px:.2f} px"

    # ------------------------------------------------------------ redraw
    def refresh(self) -> None:
        with self.acq.lock:
            frame, m = self.acq.latest_frame, self.acq.latest
            t, pos, width, fs = self.history.uniform()
            jitter, frames = self.history.jitter_rms(), self.acq.frames
        if self.acq.error:
            self.status.setText(self.acq.error)
        now = time.perf_counter()
        if now - self._last_t >= 1.0:
            self.fps_label.setText(f"{(frames - self._last_frames) / (now - self._last_t):.1f} fps")
            self._last_frames, self._last_t = frames, now
        if frame is None or m is None:
            return

        g = A.to_gray(frame)
        self.im.set_data(g)
        self.im.set_extent((0, g.shape[1], g.shape[0], 0))
        rows = np.arange(m.along_positions.size)
        if self.acq.axis == "vertical":
            self.trace.set_data(m.along_positions, rows)
        else:
            self.trace.set_data(rows, m.along_positions)

        self.lbl["pos"].setText(self._len(m.position_px))
        self.lbl["width"].setText(self._len(m.width_px))
        self.lbl["jitter"].setText(self._len(jitter))

        log = self.log_chk.isChecked()
        unit = "µm" if self.px_um > 0 else "px"
        k = self.px_um if self.px_um > 0 else 1.0
        for ax in (self.ax_t, self.ax_f, self.ax_k):
            ax.cla()
        if t.size:
            self.ax_t.plot(t, (pos - np.nanmean(pos)) * k, lw=0.8, color="#1d6fd8")
        self.ax_t.set(title="Jet position", xlabel="time (s)", ylabel=f"offset ({unit})")

        f, s = A.amplitude_spectrum(pos * k, fs) if fs > 0 else (np.zeros(0), np.zeros(0))
        fp, sp = A.peak(f, s, fmin=0.5)
        if f.size:
            self.ax_f.plot(f, s, lw=0.8, color="#7c3aed")
            if np.isfinite(fp):
                self.ax_f.axvline(fp, color="#ff3b30", lw=0.8, ls="--")
        self.lbl["peak"].setText(f"{fp:.1f} Hz  ({self._len(sp / k if k else sp)})" if np.isfinite(fp) else "–")
        self.ax_f.set(title="Wobble spectrum", xlabel="frequency (Hz)", ylabel=f"amplitude ({unit})")

        along = m.along_positions
        kf, ks = A.amplitude_spectrum(along * k, 1.0 / k if self.px_um > 0 else 1.0)
        kp, _ = A.peak(kf, ks, fmin=kf[1] if kf.size > 1 else 0.0)
        if kf.size:
            self.ax_k.plot(kf, ks, lw=0.8, color="#d97706")
        self.lbl["ripple"].setText(f"{1 / kp:.1f} {unit}" if np.isfinite(kp) and kp > 0 else "–")
        self.ax_k.set(title="Along-jet ripple spectrum", xlabel=f"spatial frequency (1/{unit})",
                      ylabel=f"amplitude ({unit})")
        if log:
            for ax in (self.ax_f, self.ax_k):
                ax.set_yscale("log")
        self.img_fig.canvas.draw_idle()
        self.plot_canvas.draw_idle()

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.acq.stop()
        event.accept()


def run(source: FrameSource, seconds: float = 3.0, px_um: float = 0.0,
        screenshot: Optional[str] = None, screenshot_after: float = 4.0) -> int:
    app = QApplication.instance() or QApplication([])
    win = JetMonitor(source, seconds=seconds, px_um=px_um)
    win.show()
    if screenshot:
        def grab():
            win.refresh()
            app.processEvents()
            win.grab().save(screenshot)
            win.close()
            app.quit()
        QTimer.singleShot(int(screenshot_after * 1000), grab)
    return app.exec_()
