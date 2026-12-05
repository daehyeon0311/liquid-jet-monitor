# Liquid Jet Monitor

![Tests](https://github.com/daehyeon0311/liquid-jet-monitor/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)

Live camera monitor for liquid sample jets used in X-ray and electron diffraction
experiments. It tracks where the jet is and how wide it is in every frame, and
shows how the jet wobbles over time and ripples along its length.

![Dashboard running against the built-in simulator](docs/screenshot.png)

The screenshot uses the built-in simulator (a 23 Hz, 3 px sideways wobble with
60 px surface ripples). No camera was connected.

## Why

A liquid jet that drifts or wobbles moves the sample out of a micrometre-sized
beam, and the diffraction signal changes with it. When the signal fluctuates
during a run, the first question is whether the jet moved. This tool answers it
live, next to the experiment, and the numbers can be saved with the run.

## What it measures

| Quantity | How |
|---|---|
| Jet position | Intensity-weighted centroid of the profile across the jet (sub-pixel) |
| Jet width | FWHM of the same profile, with interpolated edges |
| Jitter | RMS of the position over the history window |
| Wobble spectrum | FFT of the position history, Hann window, amplitude in px or µm |
| Ripple wavelength | FFT of the jet centre taken row by row along the jet |

Details that matter for real cameras:

- **Every frame is measured** on a worker thread at the camera rate. The GUI
  redraws at about 10 Hz, so the spectrum reaches the camera's Nyquist
  frequency, not the redraw rate.
- **The sample rate comes from frame timestamps**, not an assumed frame rate.
  Irregular frame intervals are resampled onto a uniform grid before the FFT.
- **Frames where no jet is found** (NaN) are interpolated instead of breaking
  the spectrum.
- **Background subtraction** removes static features such as a nozzle tip or a
  catcher edge. Take the background with the jet off.
- **Bright jets** (scattered light) and **dark jets** (shadowgraph on a
  backlight) are both supported.

## Cameras

| Source | Option | Notes |
|---|---|---|
| Simulator | `--source sim` (default) | No hardware. Known wobble and ripple, used by the tests |
| Allied Vision | `--source vimba` | Official `vmbpy` (Vimba X SDK); exposure and gain from the GUI |
| Any OpenCV camera | `--source opencv -i 0` | USB webcams and many machine-vision cameras |

Allied Vision frames arrive on the SDK's thread and go into a small queue. If
the analysis falls behind, the oldest frame is dropped so the camera never
stalls.

## Run

```bash
pip install -r requirements.txt
python jet_monitor.py                         # simulator
python jet_monitor.py --source vimba          # Allied Vision camera
python jet_monitor.py --source opencv -i 0    # webcam
python jet_monitor.py --um-per-px 1.85        # show lengths in µm
```

For Allied Vision cameras, install Vimba X and its `vmbpy` wheel from Allied
Vision first.

**Save history (CSV)** writes `t_s, position_px, width_px` for the current
history window.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The tests need only NumPy. They check sub-pixel centroid and FWHM, background
subtraction, spectrum amplitude and frequency, NaN handling, timestamp
resampling, and an end-to-end run on the simulator that must recover the known
wobble frequency, amplitude and ripple wavelength.

## Layout

| Path | Purpose |
|---|---|
| `jet_monitor.py` | Command-line entry point |
| `jetmon/analysis.py` | Position, width, spectra and history (NumPy only) |
| `jetmon/sources.py` | Simulator, OpenCV and Vimba X frame sources |
| `jetmon/app.py` | PyQt5 dashboard and acquisition thread |
| `tests/` | Unit and end-to-end tests |

## Background

This started as a quick Vimba X viewer with an FFT window, written during
liquid-jet sample-delivery work. That first version transformed the *mean image
brightness*, which tells you about the light source, not the jet. This version
tracks the jet itself, measures every frame, and is tested against a simulator
with known answers.
