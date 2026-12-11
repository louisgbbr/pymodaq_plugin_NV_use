from pymodaq.control_modules.move_utility_classes import (
    DAQ_Move_base,
    comon_parameters_fun,
    DataActuator,
    ThreadCommand,
)

import pyvisa
import numpy as np


class DAQ_Move_afg31022(DAQ_Move_base):
    """
    PyMoDAQ 5.1 actuator plugin for Tektronix AFG31022
    Controls CH2 pulse width (scan axis)
    """

    is_multiaxes = False
    _axis_names = ["Pulse Width"]
    _controller_units = "s"
    _epsilon = 1e-6
    polling_time = 0
    stage_is_slow = False

    params = comon_parameters_fun(
        is_multiaxes=False,
        axis_names=["Pulse Width"],
        epsilon=1e-6,
    ) + [
        {
            "title": "VISA address",
            "name": "visa_addr",
            "type": "str",
            "value": "USB::0x0699::0x0356::C016890::INSTR",
        },
        {
            "title": "Pulse delay (µs)",
            "name": "delay_us",
            "type": "float",
            "value": 0.0,
        },
        {
            "title": "Voltage High(V)",
            "name": "voltage",
            "type": "float",
            "value": 2.5,
            "step": 0.1,
            "tip": "High voltage level for CH2 pulse",
        },
        {
            "title": "Voltage Low(V)",
            "name": "offset",
            "type": "float",
            "value": 0.05,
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
    # Helpers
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
    # ------------------------------------------------------------------
    # INIT
    # ------------------------------------------------------------------

    def ini_stage(self, controller=None):
        try:
            self.rm  = controller if controller is not None else pyvisa.ResourceManager()
            self.afg = self.rm.open_resource(self.settings["visa_addr"])
            self.afg.timeout          = 3000
            self.afg.write_termination = "\n"
            self.afg.read_termination  = "\n"

            self._moving           = False
            self._last_valid_value = 0.0

            self.current_value = DataActuator(
                self._axis_names[0],
                data=[np.array([0.0])],
                units=self._controller_units,
            )

            # CH1 – fixed pulse (readout / sync)
            self.afg.write("OUTP1 OFF")
            self.afg.write("SOUR1:FUNC PULS")
            self.afg.write("SOUR1:FREQ 2000")
            pulse_s = self.settings["pulse_width_us"] * 1e-6
            self.afg.write(f"SOUR1:PULS:WIDT {pulse_s}")

            # CH2 – scanned pulse width
            self.afg.write("OUTP2 OFF")
            self.afg.write("SOUR2:FUNC PULS")
            self.afg.write("SOUR2:FREQ 1000")

            # Force startup voltage levels
            self.settings.child("voltage").setValue(2.5)
            self.settings.child("offset").setValue(0.0)

            # Apply voltage and offset
            self._apply_voltage()

            self.afg.write("SYST:ROSC:SOUR EXT")

            if self.settings["rf", "on"]:
                self.afg.write("OUTP1 ON")
                self.afg.write("OUTP2 ON")
                print("RF output turned ON at init")
            else:
                print("RF output kept OFF at init")

            return "AFG31022 ready", True

        except Exception as e:
            return f"AFG init failed: {e}", False

    # ------------------------------------------------------------------
    # SETTINGS CALLBACK
    # ------------------------------------------------------------------

    def commit_settings(self, param):
        if not hasattr(self, "afg"):
            return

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
                    [f"Voltage HIGH={self.settings['voltage']} V  "
                    f"LOW={self.settings['offset']} V"])
            )

    # ------------------------------------------------------------------
    # CLOSE
    # ------------------------------------------------------------------

    def close(self):
        try:
            if hasattr(self, "afg"):
                self.afg.write("OUTP1 OFF")
                self.afg.write("OUTP2 OFF")
                self.afg.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # MOVE
    # ------------------------------------------------------------------

    def move_abs(self, value, axis=None):
        try:
            self._moving       = True
            width_s            = float(value)
            self._last_valid_value = width_s
            delay_s            = float(self.settings["delay_us"]) * 1e-6
            self.afg.write(f"SOUR2:PULS:WIDT {width_s}")
            self.afg.write(f"SOUR2:PULS:DEL  {delay_s}")
        except Exception as e:
            print("Move error:", e)
        finally:
            self._moving = False

        self.emit_status(ThreadCommand("move_done", [width_s]))
        print(f"Moved to {width_s} s  delay {delay_s} s")

    def move_rel(self, value, axis=None):
        self.move_abs(self._last_valid_value + float(value))

    def stop_motion(self):
        try:
            self.afg.write("OUTP1 OFF")
            self.afg.write("OUTP2 OFF")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # READBACK
    # ------------------------------------------------------------------

    def get_actuator_value(self):
        try:
            raw = self.afg.query("SOUR2:PULS:WIDT?").strip()
            if raw in ["", None, "nan", "NAN"]:
                raise ValueError("empty VISA response")
            return float(raw)
        except Exception:
            if hasattr(self, "_last_valid_value"):
                return float(self._last_valid_value)
            return 0.0
