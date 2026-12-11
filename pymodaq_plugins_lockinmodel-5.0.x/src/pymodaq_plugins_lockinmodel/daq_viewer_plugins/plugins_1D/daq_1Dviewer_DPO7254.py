"""
PyMoDAQ 5.1 — DAQ_1DViewer plugin for the Tektronix DPO7254 oscilloscope
=========================================================================

Filename : daq_1Dviewer_DPO7254.py
Class    : DAQ_1DViewer_DPO7254

Two acquisition modes (selectable in UI)
-----------------------------------------
  Single shot  — one STOP/RUN/CURV? per grab. Fast, no averaging.
                 Works correctly with PyMoDAQ snap.
  Average mode — N software-averaged shots per grab. Each shot does
                 STOP → RUN → CURV? so the scope re-triggers every time.
                 Optional per-shot HDF5 saving (central N_SAVE_PTS).

Performance notes
-----------------
  • *OPC? only in _configure_scope, never in the shot loop.
  • WFMPRE read once per grab.
  • Viewer receives central N_DISPLAY_PTS of the averaged waveform.
"""

import os
import time as _time

import numpy as np
import h5py
import pyvisa

from pymodaq.utils.data import Axis, DataFromPlugins, DataToExport
from pymodaq.control_modules.viewer_utility_classes import (
    DAQ_Viewer_base,
    comon_parameters,
)
from pymodaq.utils.logger import set_logger, get_module_name
from pymodaq.utils.daq_utils import ThreadCommand

logger = set_logger(get_module_name(__file__))

N_DISPLAY_PTS = 1000  # sets the window to display (1/10th of the total trace), and so the resolution because 1000 points per window (ex : 2.5ns window would give 2.5ps points)
N_SAVE_PTS    = 100


class DAQ_1DViewer_DPO7254(DAQ_Viewer_base):

    hardware_averaging = False
    live_mode_available = True

    params = comon_parameters + [

        # ── Connection ────────────────────────────────────────────────
        {
            "title": "Connection",
            "name": "connection",
            "type": "group",
            "children": [
                {"title": "VISA address:", "name": "visa_address",
                 "type": "str",  "value": "TCPIP::192.168.1.100::INSTR"},
                {"title": "Timeout (ms):", "name": "timeout_ms",
                 "type": "int",  "value": 10000, "min": 1000},
                {"title": "IDN:",          "name": "idn",
                 "type": "str",  "value": "", "readonly": True},
            ],
        },

        # ── Acquisition ───────────────────────────────────────────────
        {
            "title": "Acquisition",
            "name": "acquisition",
            "type": "group",
            "children": [
                {
                    "title": "Channel",
                    "name": "channel",
                    "type": "list",
                    "limits": ["CH1", "CH2", "CH3", "CH4"],
                    "value": "CH1",
                },
                {
                    "title": "Average mode",
                    "name": "avg_mode",
                    "type": "bool_push",
                    "value": True,
                    "label": "Averaging ON",
                },
                {
                    "title": "Shots per average (N):",
                    "name": "n_avg",
                    "type": "int",
                    "value": 10,
                    "min": 1,
                    "max": 10000,
                },
                {
                    "title": "DATA:STOP (points):",
                    "name": "data_stop",
                    "type": "int",
                    "value": 10000,
                    "min": 1000,
                    "max": 10000,
                },
                {
                    "title": "Grab index:",
                    "name": "grab_index",
                    "type": "int",
                    "value": 0,
                    "readonly": True,
                },
            ],
        },

        # ── Timebase ──────────────────────────────────────────────────
        {
            "title": "Timebase",
            "name": "timebase",
            "type": "group",
            "children": [
                {"title": "Time / div (s):", "name": "time_per_div",
                 "type": "float", "value": 25e-10,
                 "min": 625e-14, "max": 10.0, "siPrefix": True, "suffix": "s"},
            ],
        },

        # ── Vertical ──────────────────────────────────────────────────
        {
            "title": "Vertical",
            "name": "vertical",
            "type": "group",
            "children": [
                {"title": "CH V/div:", "name": "ch_scale",
                 "type": "float", "value": 0.7,
                 "min": 1e-3, "max": 100.0, "siPrefix": True, "suffix": "V"},
            ],
        },

        # ── FFT phase (0D output) ───────────────────────────────────────
        {
            "title": "FFT phase",
            "name": "fft_phase",
            "type": "group",
            "children": [
                {"title": "Target freq (Hz, 0=auto):", "name": "target_freq",
                 "type": "float", "value": 0.0, "min": 0.0, "siPrefix": True,
                 "suffix": "Hz",
                 "tip": "Frequency at which to read the FFT phase of the "
                        "averaged trace. Leave at 0 to auto-pick the "
                        "dominant non-DC bin."},
            ],
        },

        # ── HDF5 saving ───────────────────────────────────────────────
        {
            "title": "HDF5 saving",
            "name": "h5_saving",
            "type": "group",
            "children": [
                {"title": "Save raw shots to HDF5:", "name": "save_h5",
                 "type": "bool", "value": False},
                {"title": "HDF5 folder:", "name": "h5_folder",
                 "type": "browsepath", "value": r"C:\Data\DPO traces",
                 "filetype": False},
            ],
        },
    ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _p(self, *path):
        return self.settings.child(*path).value()

    @staticmethod
    def _central_slice(arr: np.ndarray, n: int) -> np.ndarray:
        total = len(arr)
        if n >= total:
            return arr
        start = (total - n) // 2
        return arr[start: start + n]

    def _configure_scope(self):
        sc = self.controller
        sc.write("*CLS")
        sc.write("ACQUIRE:STATE STOP")
        sc.write("SELECT:CH1 ON")
        sc.write("SELECT:CH2 OFF")
        sc.write("SELECT:CH3 OFF")
        sc.write("SELECT:CH4 OFF")
        for i in range(1, 5):
            sc.write(f"SELECT:CH{i} OFF")

        ch = self._p("acquisition", "channel")
        sc.write(f"SELECT:{ch} ON")
        sc.write(f"DATA:SOURCE {ch}")
        sc.write(f"{ch}:SCALE {self._p('vertical','ch_scale'):.6e}")
        sc.write("CH1:POSITION 0")
        sc.write(f"HOR:MAIN:SCALE {self._p('timebase','time_per_div'):.6e}")
        sc.write("ACQUIRE:MODE SAMPLE")
        try:
            sc.write("HOR:RECORDLENGTH MAX")
        except Exception:
            pass
        #sc.write("DATA:SOURCE CH1")
        ch = self._p("acquisition", "channel")
        sc.write(f"DATA:SOURCE {ch}")
        sc.write("DATA:ENC RPB")
        sc.write("DATA:WIDTH 1")
        sc.write(f"DATA:STOP {self._p('acquisition','data_stop')}")
        sc.write("ACQUIRE:STATE RUN")
        sc.write("*OPC")
        sc.query("*ESR?")#sc.query("*OPC?")          # single synchronisation point
        logger.info("DPO7254: scope configured")

    def _read_wfmpre(self) -> dict:
        sc = self.controller
        return dict(
            xinc  = float(sc.query("WFMPRE:XINCR?")),
            xzero = float(sc.query("WFMPRE:XZERO?")),
            ymult = float(sc.query("WFMPRE:YMULT?")),
            yzero = float(sc.query("WFMPRE:YZERO?")),
            yoff  = float(sc.query("WFMPRE:YOFF?")),
        )
    def _trigger_and_read(self, wfmpre: dict, snapshot=True):
        sc = self.controller

        if snapshot:
            sc.write("ACQUIRE:STATE STOP")
            sc.write("ACQUIRE:STATE RUN")
            sc.write("DIGITIZE")

        raw = sc.query_binary_values("CURV?", datatype="B", container=np.array)

        voltage = (raw.astype(np.float64) - wfmpre["yoff"]) * wfmpre["ymult"] + wfmpre["yzero"]
        return voltage, _time.time()
    """
    def _trigger_and_read(self, wfmpre: dict):

        sc = self.controller
        sc.write("ACQUIRE:STATE STOP")
        #sc.write("ACQUIRE:STOPAFTER SEQUENCE")
        sc.write("ACQUIRE:STATE RUN")
        sc.write("DIGITIZE")

        ts  = _time.time()
        raw = sc.query_binary_values("CURV?", datatype="B", container=np.array)
        voltage = (raw.astype(np.float64) - wfmpre["yoff"]) \
                  * wfmpre["ymult"] + wfmpre["yzero"]
        return voltage, ts
    """
    def _save_h5(self, avg_idx, shot_idx, time_axis, voltage, ts, wfmpre):
        t_save = self._central_slice(time_axis, N_SAVE_PTS)
        v_save = self._central_slice(voltage,   N_SAVE_PTS)
        folder = self._p("h5_saving", "h5_folder")
        os.makedirs(folder, exist_ok=True)
        fpath = os.path.join(folder, f"avg{avg_idx:05d}_shot{shot_idx:03d}.h5")
        with h5py.File(fpath, "w") as f:
            f.create_dataset("time",    data=t_save, compression="gzip")
            f.create_dataset("voltage", data=v_save, compression="gzip")
            f.attrs["acquisition_time_unix"] = ts
            f.attrs["n_points_saved"]        = N_SAVE_PTS
            f.attrs["n_points_full_trace"]   = len(voltage)
            for k, v in wfmpre.items():
                f.attrs[k] = v
        logger.debug(f"DPO7254: saved {fpath}")

    def _compute_fft_phase(self, waveform: np.ndarray, xinc: float):
        """FFT the full-resolution averaged trace and return the phase
        (argument) at the requested frequency bin.

        If the "Target freq" setting is 0, the dominant non-DC bin is
        picked automatically (peak of |FFT|). Otherwise the bin closest
        to the requested frequency is used.

        Returns (phase_rad, freq_hz) or (np.nan, np.nan) if the trace is
        too short to FFT.
        """
        n = len(waveform)
        if n < 2:
            return np.nan, np.nan

        spectrum = np.fft.rfft(waveform - np.mean(waveform))
        freqs = np.fft.rfftfreq(n, d=xinc)

        target_freq = self._p("fft_phase", "target_freq")
        if target_freq <= 0.0:
            # auto: strongest bin, excluding DC
            idx = int(np.argmax(np.abs(spectrum[1:]))) + 1
        else:
            idx = int(np.argmin(np.abs(freqs - target_freq)))
            idx = max(idx, 1)  # never lock onto DC

        phase = float(np.angle(spectrum[idx])+np.pi)
        freq = float(freqs[idx])
        return phase, freq

    def _build_dte(self, waveform: np.ndarray, time_axis: np.ndarray,
                   n_avg: int, phase_rad: float, phase_freq: float) -> DataToExport:
        wav = self._central_slice(waveform,   N_DISPLAY_PTS)
        tax = self._central_slice(time_axis,  N_DISPLAY_PTS)
        tax = tax - tax[0]
        ch = self._p("acquisition", "channel")
        return DataToExport(
            "DPO7254",
            data=[
                DataFromPlugins(
                    name="CH1_avg",
                    data=[wav],
                    dim="Data1D",
                    axes=[Axis(label="Time", units="s", data=tax)],
                    labels=[f"{ch} avg{n_avg} (V)"],
                ),
                DataFromPlugins(
                    name="FFT_phase",
                    data=[np.array([phase_rad])],
                    dim="Data0D",
                    labels=[f"{ch} phase @ {phase_freq / 1e6:.4f} MHz (rad)"],
                ),
            ],
        )

    # ------------------------------------------------------------------
    # PyMoDAQ interface
    # ------------------------------------------------------------------

    def ini_detector(self, controller=None):
        self.emit_status(ThreadCommand("show_splash", "Connecting to DPO7254…"))
        if self.settings.child("controller_status").value() == "Slave":
            if controller is None:
                raise ValueError("Slave mode requires a valid controller.")
            self.controller = controller
        else:
            rm = pyvisa.ResourceManager()
            self.controller = rm.open_resource(self._p("connection", "visa_address"))
            self.controller.timeout = self._p("connection", "timeout_ms")

        idn = self.controller.query("*IDN?").strip()
        self.settings.child("connection", "idn").setValue(idn)
        logger.info(f"DPO7254 connected: {idn}")

        self.settings.child("acquisition", "grab_index").setValue(0)
        self._grab_index = 0

        self.emit_status(ThreadCommand("show_splash", "Configuring scope…"))
        self._configure_scope()

        dummy = DataToExport("DPO7254", data=[
            DataFromPlugins(
                name="CH1_avg", data=[np.array([0.0])], dim="Data1D",
                axes=[Axis(label="Time", units="s", data=np.array([0.0]))],
                labels=["CH1 averaged (V)"],
            ),
            DataFromPlugins(
                name="FFT_phase", data=[np.array([0.0])], dim="Data0D",
                labels=["phase (rad)"],
            ),
        ])
        self.dte_signal_temp.emit(dummy)
        self.emit_status(ThreadCommand("close_splash"))
        return "", True

    def close(self):
        try:
            if self.controller is not None:
                self.controller.write("ACQUIRE:STATE RUN")
                self.controller.close()
                logger.info("DPO7254: VISA session closed")
        except Exception as exc:
            logger.warning(f"DPO7254 close error: {exc}")

    def commit_settings(self, param):
        if not hasattr(self, "controller") or self.controller is None:
            return
        if param.name() in ("ch1_scale", "time_per_div", "data_stop"):
            self._configure_scope()

    def grab_data(self, Naverage=1, **kwargs):
        avg_mode   = self._p("acquisition", "avg_mode")
        n_avg      = self._p("acquisition", "n_avg") if avg_mode else 1
        do_save_h5 = self._p("h5_saving",  "save_h5") and avg_mode
        avg_idx    = self._grab_index
        snapshot_mode = True

        wfmpre = self._read_wfmpre()
        xinc   = wfmpre["xinc"]
        xzero  = wfmpre["xzero"]

        traces     = []
        n_pts_full = None

        for shot in range(n_avg):
            #voltage, ts = self._trigger_and_read(wfmpre)
            voltage, ts = self._trigger_and_read(wfmpre, snapshot=snapshot_mode)

            if n_pts_full is None:
                n_pts_full = len(voltage)

            traces.append(voltage)

            if do_save_h5:
                t_axis = np.arange(n_pts_full) * xinc + xzero
                try:
                    self._save_h5(avg_idx, shot, t_axis, voltage, ts, wfmpre)
                except Exception as exc:
                    logger.warning(f"DPO7254: HDF5 save failed — {exc}")

            logger.debug(f"DPO7254: grab {avg_idx}  shot {shot+1}/{n_avg}  pts={n_pts_full}")
        #print("SNAPSHOT MODE =", snapshot_mode)
        avg_waveform = np.mean(traces, axis=0)
        time_axis    = np.arange(n_pts_full) * xinc + xzero

        self._grab_index += 1
        self.settings.child("acquisition", "grab_index").setValue(self._grab_index)

        # FFT on the full-resolution averaged trace (before central slicing)
        phase_rad, phase_freq = self._compute_fft_phase(avg_waveform, xinc)

        self.dte_signal.emit(
            self._build_dte(avg_waveform, time_axis, n_avg, phase_rad, phase_freq)
        )


if __name__ == "__main__":
    from pymodaq.control_modules.viewer_utility_classes import main
    main(__file__)