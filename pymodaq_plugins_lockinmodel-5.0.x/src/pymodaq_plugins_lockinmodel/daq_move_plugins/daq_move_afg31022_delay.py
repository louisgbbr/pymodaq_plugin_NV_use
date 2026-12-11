from pymodaq.control_modules.move_utility_classes import (
    DAQ_Move_base,
    comon_parameters_fun,
    DataActuator,
    ThreadCommand,
)

import pyvisa
import numpy as np


class DAQ_Move_afg31022_delay(DAQ_Move_base):
    """
    PyMoDAQ 5.1 actuator plugin for Tektronix AFG31022
    Controls CH2 inter-pulse delay (scan axis)
    CH1: 2 kHz, 400 µs width (fixed reference/trigger)
    CH2: 1 kHz, 145 ns width (fixed), delay is scanned
    """

    is_multiaxes = False

    _axis_names = ["Intra-burst Frequency"]
    _controller_units = "s"
    _epsilon = 1e-14  # 0.1 Hz resolution

    polling_time = 0
    stage_is_slow = False

    params = comon_parameters_fun(
        is_multiaxes=False,
        axis_names=["Intra-burst Frequency"],
        epsilon=1e-14,
    ) + [
        {
            "title": "VISA address",
            "name": "visa_addr",
            "type": "str",
            "value": "USB::0x0699::0x0356::C016890::INSTR",
        },
        {
            "title": "CH2 pulse width (ns)",
            "name": "pulse_width_ns",
            "type": "float",
            "value": 145.0,
        },
        {
            "title": "Global delay (µs)",
            "name": "global_delay_us",
            "type": "float",
            "value": 0.0,
        },
        {
            "title": "Initial intra-burst freq (Hz)",
            "name": "init_freq_hz",
            "type": "float",
            "value": 1000000.0,
        },
        {
            "title": "Voltage High (V)",
            "name": "voltage",
            "type": "float",
            "value": 2.5,
            "step": 0.1,
            "tip": "High voltage level for CH2 pulse",
        },
        {
            "title": "Voltage Low (V)",
            "name": "offset",
            "type": "float",
            "value": 0,
            "step": 0.05,
            "tip": "DC offset for CH2 pulse",
        },
        {
            "title": "RF Output",
            "name": "rf",
            "type": "group",
            "children": [
                {
                    "title": "Output ON",
                    "name": "on",
                    "type": "bool",
                    "value": True,
                }
            ],
        },
        {
            "title": "Pulse width (µs)",
            "name": "pulse_width_us",
            "type": "float",
            "value": 400.0,
            "tip": "Pulse duration for CH1 in microseconds",
        },
    ]

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _apply_voltage(self):
        print("\n========== APPLY VOLTAGE ==========", flush=True)

        try:
            high = float(self.settings["voltage"])
            low = float(self.settings["offset"])

            print(f"GUI HIGH = {high} V", flush=True)
            print(f"GUI LOW  = {low} V", flush=True)

            vpp = high - low
            dc_offset = (high + low) / 2

            print(f"Calculated VPP = {vpp} V", flush=True)
            print(f"Calculated OFFSET = {dc_offset} V", flush=True)

            for ch in (1, 2):
                self.afg.write(f"SOUR{ch}:VOLT {vpp}")
                self.afg.write(f"SOUR{ch}:VOLT:OFFS {dc_offset}")
            for ch in (1, 2):
                vpp_read = self.afg.query(f"SOUR{ch}:VOLT?").strip()
                offset_read = self.afg.query(f"SOUR{ch}:VOLT:OFFS?").strip()

                print(f"CH{ch}: VPP={vpp_read} V", flush=True)
                print(f"CH{ch}: OFFSET={offset_read} V", flush=True)

                print(f"CH{ch} voltage commands sent", flush=True)

            print("========== VOLTAGE APPLIED ==========\n", flush=True)

        except Exception as e:
            print(f"VOLTAGE ERROR: {e}", flush=True)

    # ---------------- INIT ----------------
    def ini_stage(self, controller=None):
        try:
            self.rm = controller if controller is not None else pyvisa.ResourceManager()
            self.afg = self.rm.open_resource(self.settings["visa_addr"])

            self.afg.timeout = 3000
            self.afg.write_termination = "\n"
            self.afg.read_termination = "\n"

            init_period_s = 1.0 / float(self.settings["init_freq_hz"])
            self._last_valid_value = init_period_s

            pulse_width_s = float(self.settings["pulse_width_ns"]) * 1e-9
            global_delay_s = float(self.settings["global_delay_us"]) * 1e-6

            # safe init
            self.afg.write("OUTP1 OFF")
            self.afg.write("OUTP2 OFF")

            self.afg.write("SOUR1:FUNC PULS")
            self.afg.write("SOUR1:FREQ 2000")
            pulse_s = self.settings["pulse_width_us"] * 1e-6
            self.afg.write(f"SOUR1:PULS:WIDT {pulse_s}")

            self.afg.write("SOUR2:FUNC PULS")
            self.afg.write(f"SOUR2:PULS:WIDT {pulse_width_s}")
            self.afg.write(f"SOUR2:FREQ {1.0/init_period_s}")



            print("ABOUT TO APPLY VOLTAGE", flush=True)

            self._apply_voltage()
            

            # 2 cycles per burst, internally triggered at 1 kHz
            self.afg.write("SOUR2:BURS:NCYC 2")
            self.afg.write("SOUR2:BURS:MODE TRIG")
            self.afg.write("SOUR2:BURS:TRIG:SOUR INT")
            self.afg.write("SOUR2:BURS:TRIG:IRAT 1000")
            self.afg.write(f"SOUR2:BURS:TDEL {global_delay_s:.14f}")
            self.afg.write("SOUR2:BURS:STAT ON")

            self.afg.write("SYST:ROSC:SOUR EXT")

            rf_on = self.settings["rf", "on"]

            if rf_on:
                self.afg.write("OUTP1 ON")
                self.afg.write("OUTP2 ON")
                print('RF output turned ON at init')
                print("CH1 VPP:", self.afg.query("SOUR1:VOLT?"))
                print("CH1 OFFSET:", self.afg.query("SOUR1:VOLT:OFFS?"))
    
                print("CH2 VPP:", self.afg.query("SOUR2:VOLT?"))
                print("CH2 OFFSET:", self.afg.query("SOUR2:VOLT:OFFS?"))
            else:
                self.afg.write("OUTP1 OFF")
                self.afg.write("OUTP2 OFF")
                print('decided to keep RF off at init')

            return "AFG31022 delay ready", True

        except Exception as e:
            return f"AFG init failed: {e}", False

    def commit_settings(self, param):
        if param.name() == "on":
            if param.value():
                self.afg.write("OUTP1 ON")
                self.afg.write("OUTP2 ON")
            else:
                self.afg.write("OUTP1 OFF")
                self.afg.write("OUTP2 OFF")
        elif param.name() == "pulse_width_us":
            pulse_s = param.value() * 1e-6
            self.afg.write(f"SOUR1:PULS:WIDT {pulse_s}")
        elif param.name() in ("voltage", "offset"):
            self._apply_voltage()
            self.emit_status(
                ThreadCommand("Update_Status",
                    [f"CH2 voltage HIGH={self.settings['voltage']} V  "
                     f"LOW={self.settings['offset']} V"])
            )

    # ---------------- CLOSE ----------------
    def close(self):
        try:
            if hasattr(self, "afg"):
                self.afg.write("OUTP1 OFF")
                self.afg.write("OUTP2 OFF")
                self.afg.close()
        except Exception:
            pass

    # ---------------- MOVE ----------------
    def move_abs(self, value, axis=None):
        try:
            period_s = float(value)
            freq_hz = 1.0 / period_s
            self._last_valid_value = period_s
            self.afg.write(f"SOUR2:FREQ {freq_hz:.14f}")

            global_delay_s = float(self.settings["global_delay_us"]) * 1e-6
            width_s = float(self.settings["pulse_width_ns"]) * 1e-9
            self.afg.write(f"SOUR2:PULS:WIDT {width_s}")
            self.afg.write(f"SOUR2:BURS:TDEL {global_delay_s:.14f}")

            print(f"Period: {period_s*1e6:.9f} µs → freq: {freq_hz:.3f} Hz")
            print(f"Width: {width_s*1e9:.3f} ns, Global delay: {global_delay_s*1e6:.3f} µs")

        except Exception as e:
            print("Move error:", e)
        finally:
            self.emit_status(ThreadCommand('move_done', [self._last_valid_value]))

    def get_actuator_value(self):
        try:
            raw = self.afg.query("SOUR2:FREQ?").strip()
            if raw in ["", None, "nan", "NAN"]:
                raise ValueError("empty VISA response")
            return 1.0 / float(raw)
        except Exception:
            return float(self._last_valid_value) if hasattr(self, "_last_valid_value") else 100e-6

    def move_rel(self, value, axis=None):
        self.move_abs(self._last_valid_value + float(value))

    # ---------------- STOP ----------------
    def stop_motion(self):
        try:
            self.afg.write("OUTP1 OFF")
            self.afg.write("OUTP2 OFF")
        except Exception:
            pass
