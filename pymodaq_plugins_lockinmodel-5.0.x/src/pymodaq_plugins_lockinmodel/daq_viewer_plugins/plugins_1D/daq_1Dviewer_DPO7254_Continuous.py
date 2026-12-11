"""
PyMoDAQ 5.1 — DPO7254 CONTINUOUS VIEWER (no snapshots)
======================================================

This plugin assumes:
  - scope is already in ACQUIRE:STATE RUN
  - trigger is continuously running or free-running
  - CURV? returns latest waveform buffer

No DIGITIZE, no STOP/RUN cycling.
"""

import time as _time
import numpy as np
import pyvisa

from pymodaq.utils.data import Axis, DataFromPlugins, DataToExport
from pymodaq.control_modules.viewer_utility_classes import (
    DAQ_Viewer_base,
    comon_parameters,
)

N_DISPLAY_PTS = 1000


class DAQ_1DViewer_DPO7254_Continuous(DAQ_Viewer_base):

    hardware_averaging = False
    live_mode_available = True

    params = comon_parameters + [
        {
            "title": "Connection",
            "name": "connection",
            "type": "group",
            "children": [
                {"title": "VISA address:", "name": "visa_address",
                 "type": "str", "value": "TCPIP::192.168.1.100::INSTR"},
                {"title": "Timeout (ms):", "name": "timeout_ms",
                 "type": "int", "value": 5000},
            ],
        },
    ]

    # -------------------------
    # INIT
    # -------------------------
    def ini_detector(self, controller=None):

        if self.settings.child("controller_status").value() == "Slave":
            self.controller = controller
        else:
            rm = pyvisa.ResourceManager()
            self.controller = rm.open_resource(
                self.settings.child("connection", "visa_address").value()
            )
            self.controller.timeout = self.settings.child("connection", "timeout_ms").value()

        sc = self.controller

        idn = sc.query("*IDN?")
        print("Connected:", idn)

        # IMPORTANT: leave scope running
        sc.write("ACQUIRE:STATE RUN")

        return "", True

    # -------------------------
    # READ WAVEFORM PREAMBLE
    # -------------------------
    def _read_wfmpre(self):
        sc = self.controller
        return dict(
            xinc=float(sc.query("WFMPRE:XINCR?")),
            xzero=float(sc.query("WFMPRE:XZERO?")),
            ymult=float(sc.query("WFMPRE:YMULT?")),
            yzero=float(sc.query("WFMPRE:YZERO?")),
            yoff=float(sc.query("WFMPRE:YOFF?")),
        )

    # -------------------------
    # CONTINUOUS READ (NO DIGITIZE)
    # -------------------------
    def _read_continuous(self, wfmpre):

        sc = self.controller

        raw = sc.query_binary_values(
            "CURV?",
            datatype="B",
            container=np.array
        )

        voltage = (raw.astype(np.float64) - wfmpre["yoff"]) * wfmpre["ymult"] + wfmpre["yzero"]

        return voltage, _time.time()

    # -------------------------
    # MAIN LOOP
    # -------------------------
    def grab_data(self, Naverage=1, **kwargs):

        wfmpre = self._read_wfmpre()

        voltage, ts = self._read_continuous(wfmpre)

        n = len(voltage)
        xinc = wfmpre["xinc"]
        xzero = wfmpre["xzero"]

        time_axis = np.arange(n) * xinc + xzero
        time_axis = time_axis - time_axis[0]

        wav = voltage[:N_DISPLAY_PTS]
        tax = time_axis[:N_DISPLAY_PTS]

        data = DataToExport(
            "DPO7254_CONT",
            data=[
                DataFromPlugins(
                    name="CH1_live",
                    data=[wav],
                    dim="Data1D",
                    axes=[Axis(label="Time", units="s", data=tax)],
                    labels=["CH1 live (V)"],
                )
            ],
        )

        self.dte_signal.emit(data)