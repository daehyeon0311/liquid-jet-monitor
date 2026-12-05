import unittest

import numpy as np

from jetmon import analysis as A
from jetmon.sources import SimulatedJet


def gaussian(n, centre, fwhm, amp=200.0, base=20.0):
    x = np.arange(n)
    return base + amp * np.exp(-4 * np.log(2) * ((x - centre) / fwhm) ** 2)


class ProfileTests(unittest.TestCase):
    def test_centroid_subpixel(self):
        self.assertAlmostEqual(A.centroid(gaussian(200, 87.3, 12)), 87.3, places=2)

    def test_dark_jet_centroid(self):
        p = 255 - gaussian(200, 120.6, 15)
        self.assertAlmostEqual(A.centroid(p, dark_jet=True), 120.6, places=1)

    def test_fwhm(self):
        self.assertAlmostEqual(A.fwhm(gaussian(400, 200, 30)), 30.0, delta=0.3)

    def test_empty_profile_is_nan(self):
        self.assertTrue(np.isnan(A.centroid(np.full(50, 7.0))))
        self.assertTrue(np.isnan(A.fwhm(np.full(50, 7.0))))

    def test_background_subtraction_removes_static_feature(self):
        bg = np.zeros((40, 100)); bg[:, 10:14] = 200          # a bright static edge
        frame = bg + np.tile(gaussian(100, 60, 8, base=0), (40, 1))
        m = A.measure(frame, background=bg)
        self.assertAlmostEqual(m.position_px, 60, delta=0.3)

    def test_row_centroids_match_scalar(self):
        rng = np.random.default_rng(3)
        img = np.stack([gaussian(150, c, 10) for c in rng.uniform(40, 110, 30)])
        img += rng.normal(0, 2, img.shape)
        for dark in (False, True):
            src = 255 - img if dark else img
            vec = A.row_centroids(src, dark)
            ref = np.array([A.centroid(r, dark) for r in src])
            np.testing.assert_allclose(vec, ref, atol=1e-3)

    def test_horizontal_axis_and_roi(self):
        img = np.tile(gaussian(80, 30, 6)[:, None], (1, 120))   # jet runs left-right at row 30
        m = A.measure(img, axis="horizontal", roi=(0, 10, 120, 70))
        self.assertAlmostEqual(m.position_px, 20, delta=0.3)    # 30 - roi y0


class SpectrumTests(unittest.TestCase):
    def test_sine_amplitude_and_frequency(self):
        fs, f0, amp = 500.0, 37.0, 2.5
        t = np.arange(2000) / fs
        f, s = A.amplitude_spectrum(10 + amp * np.sin(2 * np.pi * f0 * t), fs)
        fp, sp = A.peak(f, s)
        self.assertAlmostEqual(fp, f0, delta=fs / 2000)
        self.assertAlmostEqual(sp, amp, delta=0.15 * amp)       # Hann scalloping < 15 %

    def test_nan_gaps_are_filled(self):
        fs = 200.0
        x = np.sin(2 * np.pi * 20 * np.arange(800) / fs)
        x[100:105] = np.nan
        fp, _ = A.peak(*A.amplitude_spectrum(x, fs))
        self.assertAlmostEqual(fp, 20, delta=0.5)

    def test_too_short(self):
        f, s = A.amplitude_spectrum(np.array([1.0, 2.0]), 10)
        self.assertEqual(f.size, 0)


class HistoryTests(unittest.TestCase):
    def test_window_and_rate_from_timestamps(self):
        h = A.PositionHistory(seconds=1.0)
        rng = np.random.default_rng(1)
        t = np.cumsum(rng.uniform(0.004, 0.006, 600))           # ~200 Hz, jittery
        for ti in t:
            h.add(ti, np.sin(2 * np.pi * 25 * ti), 10.0)
        self.assertLessEqual(h.t[-1] - h.t[0], 1.0)
        self.assertAlmostEqual(h.rate(), 200, delta=10)
        tt, pos, width, fs = h.uniform()
        fp, _ = A.peak(*A.amplitude_spectrum(pos, fs))
        self.assertAlmostEqual(fp, 25, delta=1.5)


class SimulatorEndToEnd(unittest.TestCase):
    def test_recovers_known_wobble_and_ripple(self):
        sim = SimulatedJet(width=320, height=240, fps=400, wobble_hz=37, wobble_amp_px=3,
                           ripple_wavelength_px=60, ripple_amp_px=1.5, noise=3, realtime=False)
        sim.open()
        h = A.PositionHistory(seconds=2.0)
        for _ in range(800):
            t, frame = sim.read()
            m = A.measure(frame)
            h.add(t, m.position_px, m.width_px)
        _, pos, width, fs = h.uniform()
        fp, amp = A.peak(*A.amplitude_spectrum(pos, fs), fmin=1)
        self.assertAlmostEqual(fp, 37, delta=1.0)
        self.assertAlmostEqual(amp, 3, delta=0.6)
        self.assertAlmostEqual(np.nanmean(width), 24, delta=2)

        kf, ks = A.amplitude_spectrum(m.along_positions, 1.0)
        kp, _ = A.peak(kf, ks, fmin=kf[1])
        self.assertAlmostEqual(1 / kp, 60, delta=6)


if __name__ == "__main__":
    unittest.main()
