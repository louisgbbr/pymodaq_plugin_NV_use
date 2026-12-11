from pymodaq.control_modules.move_utility_classes import (
    DAQ_Move_base,
    comon_parameters_fun,
    ThreadCommand,
)

import pyvisa


class DAQ_Move_afg31022_spin_echo(DAQ_Move_base):
    """
    Tektronix AFG31022 hardware sequence actuator.

    CH2:
        Entry 1: pi/2
        Entry 2: pi
        Entry 3: pi/2

    Entries (CH2):
        1: pi/2   (waits for the external trigger)
        2: zero waveform, repeated n times   -> free evolution tau
        3: pi
        4: zero waveform, repeated n times   -> free evolution tau
        5: pi/2   (jumps back to entry 1)

    Both delays come from the AFG sample clock (loop count n of a short
    all-zero waveform), not from the asynchronous hardware timer, so
    they do not jitter:  tau = tail + n * zero_samples / sample_rate.
    Entry 1 waits for an external trigger (AFG trigger input, e.g. a
    1 kHz TTL), so one sequence is played per trigger. The trigger
    period must be longer than the sequence (about 2 tau + pulses).

    The pi/2 and pi waveforms are already stored in the AFG memory
    (default "M:/spin_pi2.tfwx" and "M:/spin_pi.tfwx"; the full path with
    extension is required) and are imported and assigned to the
    sequence entries during initialization.
    move_abs() only updates the hardware timer and restarts
    the sequence at the first pulse.

    The AFG31022 runs at 250 MSa/s (4 ns per sample): the stored
    waveforms must have been built for this rate, and _tail_s must be a
    multiple of 4 ns.
    """

    is_multiaxes = False

    _axis_names = ["Spin Echo Delay"]
    _controller_units = "s"
    _epsilon = 4e-9

    polling_time = 0
    stage_is_slow = False

    # Common trailing zero interval in both waveform files.
    # Must match the actual waveform files.
    # 192 ns = 48 samples at 250 MSa/s.
    _tail_s = 192e-9

    # Safe value so that move_done can always be emitted
    _last_valid_value = 10e-6

    params = comon_parameters_fun(
        is_multiaxes=False,
        axis_names=["Spin Echo Delay"],
        epsilon=4e-9,
    ) + [
        {
            "title": "VISA address",
            "name": "visa_addr",
            "type": "str",
            "value": "USB0::0x0699::0x0356::C016890::INSTR",
        },
        {
            "title": "Initial free evolution delay (µs)",
            "name": "initial_tau_us",
            "type": "float",
            "value": 10.0,
        },
        {
            "title": "Pi/2 waveform (full path in AFG)",
            "name": "pi2_waveform",
            "type": "str",
            "value": "M:/spin_pi2.tfwx",
        },
        {
            "title": "Pi waveform (full path in AFG)",
            "name": "pi_waveform",
            "type": "str",
            "value": "M:/spin_pi.tfwx",
        },
        {
            "title": "Zero waveform (full path in AFG)",
            "name": "zero_waveform",
            "type": "str",
            "value": "M:/spin_zero.tfwx",
        },
        {
            "title": "Zero waveform length (samples)",
            "name": "zero_samples",
            "type": "int",
            "value": 256,
        },
        {
            "title": "Trigger repetition rate (Hz, used for the check only)",
            "name": "rep_rate",
            "type": "float",
            "value": 1000.0,
        },
        {
            "title": "Trigger slope",
            "name": "trig_slope",
            "type": "list",
            "limits": ["POSitive", "NEGative"],
            "value": "POSitive",
        },
        {
            "title": "Sampling rate (Sa/s, AFG31022 max 250 MSa/s)",
            "name": "sample_rate",
            "type": "float",
            "value": 250e6,
        },
        {
            "title": "Sequence output scale (%)",
            "name": "scale",
            "type": "float",
            "value": 100.0,
        },
        {
            "title": "Sequence output offset (V)",
            "name": "offset",
            "type": "float",
            "value": 0.0,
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
    ]

    # --------------------------------------------------
    # VISA helper
    # --------------------------------------------------

    def _write(self, command):
        self.afg.write(command)

    def _check_error(self):
        error = self.afg.query("SYST:ERR?").strip()

        if not error.startswith("0"):
            raise RuntimeError(
                f"AFG SCPI error: {error}"
            )

    def _wait_opc(self):
        # *OPC? is a query: it must be read, otherwise the reply stays in
        # the output buffer and the next query returns stale data.
        self.afg.query("*OPC?")

    # --------------------------------------------------
    # Sequence configuration (only during initialization)
    # --------------------------------------------------

    def _configure_sequence(self):

        pi2 = self.settings["pi2_waveform"]
        pi = self.settings["pi_waveform"]
        zero = self.settings["zero_waveform"]

        sample_rate = float(
            self.settings["sample_rate"]
        )

        # Enter Advanced Sequence mode
        self._write("SEQControl:STOP:IMMediate")
        self._write("SEQControl:STATe ON")

        # Start a clean sequence
        self._write("SEQuence:NEW")
        self._write("SEQControl:RMODe SEQuence")

        # Five sequence entries
        self._write("SEQuence:LENGth 5")

        self._write(
            f"SEQControl:SRATe {sample_rate}"
        )

        # CH2 output scaling
        self._write(
            f"SEQControl:SOURce2:SCALe "
            f"{self.settings['scale']}"
        )

        self._write(
            f"SEQControl:SOURce2:OFFSet "
            f"{self.settings['offset']}"
        )

        # The waveform identifier is the full path, prefix and extension
        # included (M:/ = internal memory, U:/ = USB). SEQuence:NEW empties
        # the waveform list, so the files are imported again here.
        self._write(f'WLISt:WAVeform:IMPort "{pi2}"')
        self._wait_opc()
        self._write(f'WLISt:WAVeform:IMPort "{pi}"')
        self._wait_opc()
        self._write(f'WLISt:WAVeform:IMPort "{zero}"')
        self._wait_opc()
        self._check_error()          # a wrong path is reported here

        # Assign the waveforms to CH2
        self._write(f'SEQuence:ELEM1:WAVeform2 "{pi2}"')
        self._write(f'SEQuence:ELEM2:WAVeform2 "{zero}"')
        self._write(f'SEQuence:ELEM3:WAVeform2 "{pi}"')
        self._write(f'SEQuence:ELEM4:WAVeform2 "{zero}"')
        self._write(f'SEQuence:ELEM5:WAVeform2 "{pi2}"')

        # Entry 1 waits for the external trigger (1 kHz repetition)
        self._write(
            f"TRIGger:SEQuence:SLOPe {self.settings['trig_slope']}"
        )
        self._write("SEQuence:ELEM1:TWAit 1")
        self._write("SEQuence:ELEM1:TWAit:EVENt EXT")

        # Entries 2 and 4 (free evolution): loop count set in _set_tau
        self._write("SEQuence:ELEM2:LOOP:COUNt 1")
        self._write("SEQuence:ELEM4:LOOP:COUNt 1")

        # Last entry jumps back to entry 1
        self._write("SEQuence:ELEM5:GOTO:STATe 1")
        self._write("SEQuence:ELEM5:GOTO:INDex 1")

        self._check_error()

    # --------------------------------------------------
    # Hardware delay
    # --------------------------------------------------

    def _step_s(self):
        # Duration of one loop of the zero waveform
        return (
            float(self.settings["zero_samples"])
            / float(self.settings["sample_rate"])
        )

    def _set_tau(self, tau_s):

        step = self._step_s()

        # Loop count of the zero waveform (1 ... 1e6), tau on a grid of
        # 'step': tau = tail + n * step
        n = int(round((float(tau_s) - self._tail_s) / step))

        if n < 1 or n > 1000000:
            raise ValueError(
                f"tau = {tau_s * 1e6:.3f} us is out of range: "
                f"minimum {(self._tail_s + step) * 1e6:.3f} us, "
                f"maximum {(self._tail_s + 1e6 * step) * 1e6:.0f} us "
                f"(step {step * 1e9:.0f} ns)."
            )

        tau_real = self._tail_s + n * step

        # The whole sequence (about 2 tau) must fit in one trigger period,
        # otherwise triggers arriving during the sequence are ignored.
        period = 1.0 / float(self.settings["rep_rate"])

        if 2 * tau_real >= period:
            raise ValueError(
                f"tau = {tau_real * 1e6:.3f} us is too long for a "
                f"{self.settings['rep_rate']:g} Hz trigger: "
                f"2*tau must stay below {period * 1e6:.0f} us."
            )

        # Only the two loop counts change here (sequence is stopped)
        self._write(f"SEQuence:ELEM2:LOOP:COUNt {n}")
        self._write(f"SEQuence:ELEM4:LOOP:COUNt {n}")

        self._check_error()

        self._last_valid_value = tau_real

    # --------------------------------------------------
    # Initialization
    # --------------------------------------------------

    def ini_stage(self, controller=None):

        try:
            self.rm = (
                controller
                if controller is not None
                else pyvisa.ResourceManager()
            )

            self.afg = self.rm.open_resource(
                self.settings["visa_addr"]
            )

            self.afg.timeout = 10000
            self.afg.write_termination = "\n"
            self.afg.read_termination = "\n"

            print(
                "AFG identification:",
                self.afg.query("*IDN?").strip()
            )

            # Check available licenses
            print(
                "AFG licenses:",
                self.afg.query("LIC:LIST?")
            )

            # Safe output state
            self._write("OUTP1 OFF")
            self._write("OUTP2 OFF")

            # Configure the sequence once
            self._configure_sequence()

            # Initial delay
            tau = (
                float(self.settings["initial_tau_us"])
                * 1e-6
            )

            self._set_tau(tau)

            # Start the hardware sequencer
            if self.settings["rf", "on"]:

                self._write("OUTP2 ON")
                self._write("SEQControl:RUN:IMMediate")

                print("Spin echo sequence running")

            else:
                self._write("OUTP2 OFF")

            return "AFG31022 Spin Echo ready", True

        except Exception as e:

            print("AFG initialization error:", e)

            return f"AFG initialization failed: {e}", False

    # --------------------------------------------------
    # PyMoDAQ actuator
    # --------------------------------------------------

    def move_abs(self, value, axis=None):

        try:

            tau = float(value)

            # Stop the current sequence, but leave RF output enabled.
            self._write("SEQControl:STOP:IMMediate")

            # Change only the hardware timer
            self._set_tau(tau)

            # Restart from the first pi/2 pulse
            self._write("SEQControl:RUN:IMMediate")

            print(
                f"Spin echo delay = {tau * 1e6:.6f} us"
            )

        except Exception as e:

            print("Spin echo move error:", e)

        finally:

            self.emit_status(
                ThreadCommand(
                    "move_done",
                    [self._last_valid_value]
                )
            )

    def move_rel(self, value, axis=None):

        self.move_abs(
            self._last_valid_value + float(value)
        )

    def get_actuator_value(self):

        try:

            n = int(float(
                self.afg.query(
                    "SEQuence:ELEM2:LOOP:COUNt?"
                ).strip()
            ))

            return self._tail_s + n * self._step_s()

        except Exception:

            return getattr(
                self,
                "_last_valid_value",
                10e-6
            )

    # --------------------------------------------------
    # Settings
    # --------------------------------------------------

    def commit_settings(self, param):

        if param.name() == "on":

            if param.value():

                self._write("OUTP2 ON")

                # Start sequence if it has stopped
                self._write("SEQControl:RUN:IMMediate")

            else:

                self._write("SEQControl:STOP:IMMediate")
                self._write("OUTP2 OFF")

    # --------------------------------------------------
    # Stop and close
    # --------------------------------------------------

    def stop_motion(self):

        try:

            self._write("SEQControl:STOP:IMMediate")

            self._write("OUTP2 OFF")

        except Exception:
            pass

    def close(self):

        try:

            if hasattr(self, "afg"):

                self._write("SEQControl:STOP:IMMediate")

                self._write("OUTP1 OFF")
                self._write("OUTP2 OFF")

                self.afg.close()

            if hasattr(self, "rm"):
                self.rm.close()

        except Exception:
            pass