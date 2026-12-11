from pymodaq.control_modules.move_utility_classes import (
    DAQ_Move_base,
    comon_parameters_fun,
    ThreadCommand,
)

import numpy as np
import time
import pyvisa


class DAQ_Move_spin_T2_star(DAQ_Move_base):
    """
    Tektronix AFG31022 Ramsey (T2*) actuator, BASIC MODE (no sequence license).

    CH2 only: one arbitrary waveform in external-triggered burst mode,
    N cycles = 1. Every trigger plays

        pi/2 pulse | tau | pi/2 pulse

    once, then the output idles at 0 V until the next trigger.
    tau = free evolution between the end of the first pulse and the start
    of the second one = n_delay * 4 ns.

    CH1 is NOT touched by this plugin: configure it manually on the AFG.
    The trigger source/slope are global on the AFG and are set by this
    plugin at initialization.

    The waveform has a FIXED length (max_seq_us at the sample rate), so the
    playback frequency never changes between scan points: only the contents
    of the waveform change.
    """

    is_multiaxes = False

    _axis_names = ["Ramsey Delay"]
    _controller_units = "s"
    _epsilon = 4e-9

    polling_time = 0
    stage_is_slow = False

    _code_max = 16383
    _min_points = 256
    _last_valid_value = 10e-6

    # leading zero samples, so the burst idle level is certainly 0 V
    _lead = 16

    params = comon_parameters_fun(
        is_multiaxes=False,
        axis_names=["Ramsey Delay"],
        epsilon=4e-9,
    ) + [
        {"title": "VISA address", "name": "visa_addr", "type": "str",
         "value": "USB0::0x0699::0x0356::C016890::INSTR"},
        {"title": "Initial free evolution delay (µs)", "name": "initial_tau_us",
         "type": "float", "value": 1.0},
        {"title": "Pi/2 pulse length (samples)", "name": "pi2_samples",
         "type": "int", "value": 18},
        {"title": "Pulse level at the load (V)", "name": "pulse_v",
         "type": "float", "value": 2.0},
        {"title": "Output load", "name": "load", "type": "list",
         "limits": ["50", "INFinity"], "value": "50"},
        {"title": "CH2 sample rate (Sa/s, max 250 MSa/s)", "name": "sample_rate",
         "type": "float", "value": 250e6},
        {"title": "Fixed waveform length (µs)", "name": "max_seq_us",
         "type": "float", "value": 50.0},
        {"title": "Trigger repetition rate (Hz, used for the check only)",
         "name": "rep_rate", "type": "float", "value": 1000.0},
        {"title": "Trigger slope", "name": "trig_slope", "type": "list",
         "limits": ["POSitive", "NEGative"], "value": "POSitive"},
        {"title": "Sample bytes big-endian", "name": "big_endian",
         "type": "bool", "value": True},
        {"title": "RF Output", "name": "rf", "type": "group", "children": [
            {"title": "Output ON", "name": "on", "type": "bool", "value": True}
        ]},
    ]

    # --------------------------------------------------
    # VISA helpers
    # --------------------------------------------------

    def _write(self, command):
        self.afg.write(command)

    def _check_error(self):
        error = self.afg.query("SYST:ERR?").strip()
        if not error.startswith("0"):
            raise RuntimeError(f"AFG SCPI error: {error}")

    def _wait_opc(self, stage="operation"):

        t0 = time.perf_counter()

        try:
            result = self.afg.query("*OPC?")
            elapsed = time.perf_counter() - t0
            print(
                f"AFG {stage}: completed in {elapsed:.3f} s "
                f"(response={result.strip()})"
            )

        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(
                f"AFG TIMEOUT during {stage} after "
                f"{elapsed:.3f} s: {e}"
            )
            raise

    def _to_codes(self, wave):
        # -1 ... +1  ->  0 ... 16383  (0 V = mid-scale)
        codes = np.round((wave + 1.0) / 2.0 * self._code_max)
        return np.clip(codes, 0, self._code_max).astype(np.uint16)

    # --------------------------------------------------
    # Waveform
    # --------------------------------------------------

    def _n_fixed(self):
        n = int(round(
            float(self.settings["max_seq_us"]) * 1e-6
            * float(self.settings["sample_rate"])
        ))
        return max(n, self._min_points)

    def _build_waveform(self, n_delay):
        """pi/2 | n_delay zeros | pi/2, zero padded to the fixed length."""

        n_pi2 = int(self.settings["pi2_samples"])

        wave = np.concatenate([
            np.zeros(self._lead),
            np.full(n_pi2, 1.0),
            np.zeros(n_delay),
            np.full(n_pi2, 1.0),
        ])

        return np.concatenate(
            [wave, np.zeros(self._n_fixed() - len(wave))]
        )

    def _load_channel(self, ch, wave, rate, level_v):

        codes = self._to_codes(wave)

        # Upload directly to the AFG edit memory
        self.afg.write_binary_values(
            "DATA:DATA EMEMory,",
            codes,
            datatype="H",
            is_big_endian=bool(self.settings["big_endian"]),
        )
        self._wait_opc("upload")

        # Select edit memory as the output waveform
        self._write(f"SOURce{ch}:FUNCtion EMEMory")
        self._wait_opc("select")

        # Timing and amplitude (waveform is -1..+1, so Vpp = 2 * level)
        self._write(f"SOURce{ch}:FREQuency {rate / len(codes):.12g}")
        self._write(
            f"SOURce{ch}:VOLTage:LEVel:IMMediate:AMPLitude "
            f"{2.0 * level_v:.6g}"
        )
        self._write(f"SOURce{ch}:VOLTage:LEVel:IMMediate:OFFSet 0")
        self._wait_opc("freq/amp")

    def _burst_setup(self, ch):
        self._write(f"OUTPut{ch}:IMPedance {self.settings['load']}")
        self._write(f"SOURce{ch}:BURSt:MODE TRIGgered")
        self._write(f"SOURce{ch}:BURSt:NCYCles 1")
        self._write(f"SOURce{ch}:BURSt:TDELay 0")
        self._write(f"SOURce{ch}:BURSt:STATe ON")

    def _set_tau(self, tau_s):

        rate = float(self.settings["sample_rate"])
        step = 1.0 / rate

        n_delay = int(round(float(tau_s) / step))
        n_pi2 = int(self.settings["pi2_samples"])

        total = self._lead + 2 * n_pi2 + n_delay
        n_fixed = self._n_fixed()

        if n_delay < 1:
            raise ValueError(
                f"Requested delay too short (minimum {step * 1e9:.0f} ns)."
            )

        # keep at least `_lead` zero samples after the last pulse
        if total + self._lead > n_fixed:
            raise ValueError(
                f"Ramsey sequence of {total * step * 1e6:.2f} us does not "
                f"fit in the {n_fixed * step * 1e6:.2f} us waveform: tau "
                f"must stay below "
                f"{(n_fixed - self._lead - 2 * n_pi2 - self._lead) * step * 1e6:.2f} us."
            )

        if n_fixed * step >= 1.0 / float(self.settings["rep_rate"]):
            raise ValueError("Waveform is longer than the trigger period.")

        self._load_channel(
            2, self._build_waveform(n_delay), rate,
            float(self.settings["pulse_v"]),
        )

        self._check_error()
        self._last_valid_value = n_delay * step

    # --------------------------------------------------
    # Initialization
    # --------------------------------------------------

    def ini_stage(self, controller=None):

        try:
            self.rm = (
                controller if controller is not None
                else pyvisa.ResourceManager()
            )
            self.afg = self.rm.open_resource(self.settings["visa_addr"])
            self.afg.timeout = 10000
            self.afg.write_termination = "\n"
            self.afg.read_termination = "\n"

            print("AFG identification:", self.afg.query("*IDN?").strip())

            self._write("OUTP2 OFF")

            # External trigger (global on the AFG, shared with CH1)
            self._write("TRIGger:SEQuence:SOURce EXTernal")
            self._write(
                f"TRIGger:SEQuence:SLOPe {self.settings['trig_slope']}"
            )

            self._set_tau(float(self.settings["initial_tau_us"]) * 1e-6)

            self._burst_setup(2)
            self._check_error()

            on = "ON" if self.settings["rf", "on"] else "OFF"
            self._write(f"OUTP2 {on}")

            return "AFG31022 Ramsey T2* ready", True

        except Exception as e:
            print("AFG initialization error:", e)
            return f"AFG initialization failed: {e}", False

    # --------------------------------------------------
    # PyMoDAQ actuator
    # --------------------------------------------------

    def move_abs(self, value, axis=None):

        try:
            # No stop needed: the new waveform is picked up between bursts.
            self._set_tau(float(value))
            print(f"Ramsey delay = {self._last_valid_value * 1e6:.6f} us")

        except Exception as e:
            print("Ramsey move error:", e)
            try:
                print("AFG error queue:", self.afg.query("SYST:ERR?"))
            except Exception:
                pass
            try:
                self.afg.clear()
            except Exception:
                pass

        finally:
            self.emit_status(
                ThreadCommand("move_done", [self._last_valid_value])
            )

    def move_rel(self, value, axis=None):
        self.move_abs(self._last_valid_value + float(value))

    def get_actuator_value(self):
        return getattr(self, "_last_valid_value", 10e-6)

    # --------------------------------------------------
    # Settings
    # --------------------------------------------------

    def commit_settings(self, param):

        try:
            if param.name() in ("pulse_v", "load"):
                self._write(f"OUTPut2:IMPedance {self.settings['load']}")
                self._write(
                    "SOURce2:VOLTage:LEVel:IMMediate:AMPLitude "
                    f"{2.0 * float(self.settings['pulse_v']):.6g}"
                )
                self._check_error()
        except Exception as e:
            print("Level setting error:", e)

        if param.name() == "on":
            state = "ON" if param.value() else "OFF"
            self._write(f"OUTP2 {state}")

    # --------------------------------------------------
    # Stop and close
    # --------------------------------------------------

    def stop_motion(self):
        try:
            self._write("OUTP2 OFF")
        except Exception:
            pass

    def close(self):
        try:
            if hasattr(self, "afg"):
                self._write("OUTP2 OFF")
                self.afg.close()
            if hasattr(self, "rm"):
                self.rm.close()
        except Exception:
            pass