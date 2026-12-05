"""Start the liquid-jet monitor.

    python jet_monitor.py                      # synthetic jet, no hardware needed
    python jet_monitor.py --source vimba       # Allied Vision camera (Vimba X / vmbpy)
    python jet_monitor.py --source opencv -i 0 # any camera OpenCV can open
"""
import argparse
import sys

from jetmon.sources import make_source


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Live liquid-jet position and wobble monitor")
    p.add_argument("--source", default="sim", choices=["sim", "opencv", "vimba"])
    p.add_argument("-i", "--index", type=int, default=0, help="OpenCV camera index")
    p.add_argument("--camera-id", help="Vimba camera ID (default: first camera found)")
    p.add_argument("--history", type=float, default=3.0, help="seconds of history for the spectra")
    p.add_argument("--um-per-px", type=float, default=0.0, help="image scale; 0 shows pixels")
    p.add_argument("--sim-wobble-hz", type=float, default=23.0, help="simulator wobble frequency")
    p.add_argument("--screenshot", help="save a window screenshot after a few seconds, then exit")
    a = p.parse_args(argv)

    if a.source == "sim":
        src = make_source("sim", wobble_hz=a.sim_wobble_hz)
    elif a.source == "opencv":
        src = make_source("opencv", index=a.index)
    else:
        src = make_source("vimba", camera_id=a.camera_id)

    from jetmon.app import run
    return run(src, seconds=a.history, px_um=a.um_per_px, screenshot=a.screenshot)


if __name__ == "__main__":
    sys.exit(main())
