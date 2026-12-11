from pymodaq.control_modules.move_utility_classes import (
    DAQ_Move_base,
    comon_parameters_fun,
    ThreadCommand,
)

import numpy as np
import time
import pyvisa


class DAQ_Move_afg31022_spin_echov3(DAQ_Move_base):
    """
    Tektronix AFG31022 spin-echo actuator, BASIC MODE (no sequence license).

    CH2 only: one arbitrary waveform in external-triggered burst mode,
    N cycles = 1. Every trigger plays  pi/2 | tau | pi | tau | pi/2  once,
    then the output idles at 0 V until the next trigger.

    CH1 is NOT touched by this plugin: configure it manually on the AFG.
    Note that the trigger source/slope are global on the AFG and are set
    by this plugin at initialization.

    The waveform frequency is set to  f = sample_rate / n_points  so that
    one point lasts exactly 1/sample_rate (4 ns at 250 MSa/s).
    """

    is_multiaxes = False

    _axis_names = ["Spin Echo Delay"]
    _controller_units = "s"
    _epsilon = 4e-9

    polling_time = 0
    stage_is_slow = False

    _code_max = 16383
    _min_points = 256
    _last_valid_value = 10e-6

    # leading zero samples on CH2, so the burst idle level is certainly 0 V
    _ch2_lead = 16

    params = comon_parameters_fun(
        is_multiaxes=False,
        axis_names=["Spin Echo Delay"],
        epsilon=4e-9,
    ) + [
        {"title": "VISA address", "name": "visa_addr", "type": "str",
         "value": "USB0::0x0699::0x0356::C016890::INSTR"},
        {"title": "Initial free evolution delay (µs)", "name": "initial_tau_us",
         "type": "float", "value": 10.0},
        {"title": "Pi/2 pulse length (samples)", "name": "pi2_samples",
         "type": "int", "value": 18},
        {"title": "Pi pulse length (samples)", "name": "pi_samples",
         "type": "int", "value": 36},
        {"title": "Pulse level at the load (V)", "name": "pulse_v",
         "type": "float", "value": 2.0},
        {"title": "Output load", "name": "load", "type": "list",
         "limits": ["50", "INFinity"], "value": "50"},
        {"title": "CH2 sample rate (Sa/s, max 250 MSa/s)", "name": "sample_rate",
         "type": "float", "value": 250e6},
        {"title": "Max echo length (µs)", "name": "max_seq_us",
         "type": "float", "value": 50.0},
        {"title": "Waveform file folder", "name": "wf_folder", "type": "str",
         "value": "M:/"},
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
    # Load a waveform into one channel
    # --------------------------------------------------

    def _load_channel(self, ch, wave, path, rate, level_v):

        codes = self._to_codes(wave)

        # Upload directly to the AFG edit memory
        self.afg.write_binary_values(
            "DATA:DATA EMEMory,",
            codes,
            datatype="H",
            is_big_endian=bool(self.settings["big_endian"]),
        )

        self._wait_opc()

        # Select edit memory directly as the output waveform
        self._write(f"SOURce{ch}:FUNCtion EMEMory")
        self._wait_opc()

        # Timing and amplitude
        self._write(f"SOURce{ch}:FREQuency {rate / len(codes):.12g}")
        self._write(
            f"SOURce{ch}:VOLTage:LEVel:IMMediate:AMPLitude "
            f"{2.0 * level_v:.6g}"
        )
        self._write(
            f"SOURce{ch}:VOLTage:LEVel:IMMediate:OFFSet 0"
        )

        self._wait_opc()

    def _burst_setup(self, ch):
        self._write(f"OUTPut{ch}:IMPedance {self.settings['load']}")
        self._write(f"SOURce{ch}:BURSt:MODE TRIGgered")
        self._write(f"SOURce{ch}:BURSt:NCYCles 1")
        self._write(f"SOURce{ch}:BURSt:TDELay 0")
        self._write(f"SOURce{ch}:BURSt:STATe ON")

    # --------------------------------------------------
    # CH2 echo waveform
    # --------------------------------------------------

    def _build_waveform(self, n_delay):

        n_pi2 = int(self.settings["pi2_samples"])
        n_pi = int(self.settings["pi_samples"])

        wave = np.concatenate([
            np.zeros(self._ch2_lead),
            np.full(n_pi2, 1.0),
            np.zeros(n_delay),
            np.full(n_pi, 1.0),
            np.zeros(n_delay),
            np.full(n_pi2, 1.0),
        ])
        n_fixed = int(round(
            float(self.settings["max_seq_us"]) * 1e-6
            * float(self.settings["sample_rate"])
        ))
        wave = np.concatenate([wave, np.zeros(max(n_fixed, self._min_points) - len(wave))])
        return wave

    def _set_tau(self, tau_s):

        rate = float(self.settings["sample_rate"])
        step = 1.0 / rate

        n_delay = int(round(float(tau_s) / step))

        n_pi2 = int(self.settings["pi2_samples"])
        n_pi = int(self.settings["pi_samples"])

        total = 2 * n_pi2 + n_pi + 2 * n_delay + 2 * self._ch2_lead
        max_total = int(float(self.settings["max_seq_us"]) * 1e-6 / step)

        if n_delay < 1:
            raise ValueError(
                f"Requested delay too short (minimum {step * 1e9:.0f} ns)."
            )

        if total > max_total:
            raise ValueError(
                f"Echo of {total * step * 1e6:.2f} us exceeds the "
                f"{self.settings['max_seq_us']:g} us limit."
            )

        wave = self._build_waveform(n_delay)

        if len(wave) * step >= 1.0 / float(self.settings["rep_rate"]):
            raise ValueError("Echo waveform is longer than the trigger period.")

        # alternate file names so the file in use is never overwritten
        self._wf_toggle = 1 - self._wf_toggle
        path = f"{self.settings['wf_folder']}spin_echo_{self._wf_toggle}.tfwx"

        self._load_channel(
            2, wave, path, rate, float(self.settings["pulse_v"])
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


            # External trigger shared by both channels
            self._write("TRIGger:SEQuence:SOURce EXTernal")
            self._write(f"TRIGger:SEQuence:SLOPe {self.settings['trig_slope']}")

            self._wf_toggle = 0

            self._set_tau(float(self.settings["initial_tau_us"]) * 1e-6)

            self._burst_setup(2)
            self._check_error()

            on = "ON" if self.settings["rf", "on"] else "OFF"
            self._write(f"OUTP2 {on}")

            return "AFG31022 Spin Echo (basic mode) ready", True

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
            print(f"Spin echo delay = {self._last_valid_value * 1e6:.6f} us")

        except Exception as e:
            print("Spin echo move error:", e)
            try:
                print("AFG error queue:", self.afg.query("SYST:ERR?"))
            except Exception:
                pass
            self.afg.clear()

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