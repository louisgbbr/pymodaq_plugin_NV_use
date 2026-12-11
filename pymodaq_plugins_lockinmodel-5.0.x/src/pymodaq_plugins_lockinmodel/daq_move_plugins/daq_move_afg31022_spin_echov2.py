from pymodaq.control_modules.move_utility_classes import (
    DAQ_Move_base,
    comon_parameters_fun,
    ThreadCommand,
)

import numpy as np
import pyvisa


class DAQ_Move_afg31022_spin_echov2(DAQ_Move_base):
    """
    Tektronix AFG31022 spin-echo actuator (CH2) + fixed gate sequence (CH1).

    CH2: for every delay tau the plugin builds ONE waveform

        pi/2 pulse | tau | pi pulse | tau | pi/2 pulse   (+ zero padding)

    uploads it to the AFG edit memory, stores it as a .tfwx file in the
    internal memory and assigns it to the first sequence entry. The
    entry waits for an external trigger (AFG trigger input, e.g. 1 kHz).

    CH1 (added): after every trigger, fixed sequence

        25 us nothing | 400 us high | 100 us nothing | 400 us high

    CH1 and CH2 share the same sequence elements, so the CH1 pattern is
    built from 4 elements (repeated short constant waveforms). CH2 plays
    the echo waveform in element 1 and zeros in elements 2-4. After
    element 4 the sequence jumps back to element 1 and waits for the next
    trigger.

    All timing comes from the 250 MSa/s sample clock (4 ns per sample):
    no hardware timer, no jitter.
    tau = free evolution between the end of one pulse and the start
    of the next = n_delay * 4 ns.
    """

    is_multiaxes = False

    _axis_names = ["Spin Echo Delay"]
    _controller_units = "s"
    _epsilon = 4e-9

    polling_time = 0
    stage_is_slow = False

    # AFG31000 waveform memory: 14-bit codes
    _code_max = 16383

    # Minimum waveform length accepted by the AFG (points)
    _min_points = 256

    # Safe value so that move_done can always be emitted
    _last_valid_value = 10e-6

    # ---- CH1 gate sequence (added) ----
    _ch1_delay_s = 40e-6      # nothing after the trigger
    _ch1_high1_s = 400e-6     # first high level
    _ch1_gap_s = 100e-6       # nothing
    _ch1_high2_s = 400e-6     # second high level
    _ch1_unit_s = 2.5e-6      # building-block waveform (repeated via loop count)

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
            "title": "Pi/2 pulse length (samples)",
            "name": "pi2_samples",
            "type": "int",
            "value": 18,
        },
        {
            "title": "Pi pulse length (samples)",
            "name": "pi_samples",
            "type": "int",
            "value": 36,
        },
        {
            "title": "Pulse level (V)",
            "name": "pulse_v",
            "type": "float",
            "value": 2.0,
        },
        {
            "title": "Measured pulse height at output scale 100% (V)",
            "name": "fs_at_100",
            "type": "float",
            "value": 1.0,
        },
        {
            "title": "CH1 gate level (V)",
            "name": "ch1_v",
            "type": "float",
            "value": 2.5,
        },
        {
            "title": "CH1 measured height at output scale 100% (V)",
            "name": "fs1_at_100",
            "type": "float",
            "value": 1.0,
        },
        {
            "title": "Max sequence length (µs)",
            "name": "max_seq_us",
            "type": "float",
            "value": 50.0,
        },
        {
            "title": "Waveform file folder",
            "name": "wf_folder",
            "type": "str",
            "value": "M:/",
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
            "title": "Sample bytes big-endian",
            "name": "big_endian",
            "type": "bool",
            "value": True,
        },
        {
            "title": "Sampling rate (Sa/s, AFG31022 max 250 MSa/s)",
            "name": "sample_rate",
            "type": "float",
            "value": 250e6,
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

    def _clear_errors(self):
        for _ in range(20):
            if self.afg.query("SYST:ERR?").strip().startswith("0"):
                break

    # --------------------------------------------------
    # Output voltage
    # --------------------------------------------------

    def _scale_percent(self):
        """
        Output scale (%) giving 'pulse_v' at the pulses.
        fs_at_100 = pulse height measured at the load for a scale of 100%
        (the AFG amplitude setting and the load impedance enter here).
        """

        scale = (
            100.0
            * float(self.settings["pulse_v"])
            / float(self.settings["fs_at_100"])
        )

        if not 0.0 < scale <= 1000.0:
            raise ValueError(
                f"Output scale of {scale:.1f}% is outside 0-1000%."
            )

        return scale

    def _write_scale(self):
        self._write(
            f"SEQControl:SOURce2:SCALe {self._scale_percent():.6g}"
        )

    def _scale_percent_ch1(self):
        """Same as _scale_percent(), for the CH1 gate level."""

        scale = (
            100.0
            * float(self.settings["ch1_v"])
            / float(self.settings["fs1_at_100"])
        )

        if not 0.0 < scale <= 1000.0:
            raise ValueError(
                f"CH1 output scale of {scale:.1f}% is outside 0-1000%."
            )

        return scale

    def _write_scale_ch1(self):
        self._write(
            f"SEQControl:SOURce1:SCALe {self._scale_percent_ch1():.6g}"
        )

    # --------------------------------------------------
    # Waveform generation
    # --------------------------------------------------

    def _ch1_delay_samples(self):
        return int(round(
            self._ch1_delay_s * float(self.settings["sample_rate"])
        ))

    def _build_waveform(self, n_delay):
        """
        pi/2 | n_delay zeros | pi | n_delay zeros | pi/2  (+ zero padding)
        The pulses use the full 14-bit range (+1); the voltage is set by the
        output scale (SEQControl:SOURce2:SCALe), see _scale_percent().
        """

        n_pi2 = int(self.settings["pi2_samples"])
        n_pi = int(self.settings["pi_samples"])

        level = 1.0

        wave = np.concatenate([
            np.full(n_pi2, level),
            np.zeros(n_delay),
            np.full(n_pi, level),
            np.zeros(n_delay),
            np.full(n_pi2, level),
        ])

        # AFG minimum length: pad with zeros at the end.
        # CH1 element 1 is the 25 us delay, so the CH2 waveform is padded
        # to the same length (both channels share the sequence element).
        min_len = max(self._min_points, self._ch1_delay_samples())

        if len(wave) < min_len:
            wave = np.concatenate(
                [wave, np.zeros(min_len - len(wave))]
            )

        return wave

    def _to_codes(self, wave):
        # -1 ... +1  ->  0 ... 16383  (0 V = mid-scale)
        codes = np.round((wave + 1.0) / 2.0 * self._code_max)

        return np.clip(codes, 0, self._code_max).astype(np.uint16)

    # --------------------------------------------------
    # Waveform upload helper (added, same 3 steps as in _set_tau)
    # --------------------------------------------------

    def _upload_waveform(self, codes, path, delete_first=False):

        if delete_first:
            try:
                self._write(f'WLISt:WAVeform:DELete "{path}"')
                self._wait_opc()
                self._clear_errors()
            except Exception:
                pass

        # 1) samples -> edit memory 1
        self.afg.write_binary_values(
            "DATA:DATA EMEMory1,",
            codes,
            datatype="H",
            is_big_endian=bool(self.settings["big_endian"]),
        )
        self._wait_opc()

        # 2) edit memory -> file in the AFG internal memory
        self._write(f'MMEMory:STORe:TRACe EMEMory1,"{path}"')
        self._wait_opc()

        # 3) file -> waveform list
        self._write(f'WLISt:WAVeform:IMPort "{path}"')
        self._wait_opc()

    # --------------------------------------------------
    # CH1 gate sequence (added, built once at initialization)
    # --------------------------------------------------

    def _configure_ch1(self):

        sample_rate = float(self.settings["sample_rate"])
        folder = self.settings["wf_folder"]

        n_unit = int(round(self._ch1_unit_s * sample_rate))
        n_delay = self._ch1_delay_samples()

        if n_unit < self._min_points:
            raise ValueError(
                "Sampling rate too low for the CH1 building-block "
                f"waveform ({n_unit} < {self._min_points} points)."
            )

        total_ch1 = (
            self._ch1_delay_s
            + self._ch1_high1_s
            + self._ch1_gap_s
            + self._ch1_high2_s
        )

        if total_ch1 >= 1.0 / float(self.settings["rep_rate"]):
            raise ValueError(
                f"CH1 sequence ({total_ch1 * 1e6:.0f} us) is longer than "
                "the trigger period."
            )

        # CH1 / CH2 building blocks (0 V = mid-scale, high = full scale)
        low_delay = self._to_codes(np.zeros(n_delay))
        low_unit = self._to_codes(np.zeros(n_unit))
        high_unit = self._to_codes(np.ones(n_unit))
        zero_unit = low_unit  # CH2 idle waveform

        p_delay = f"{folder}ch1_delay.tfwx"
        p_low = f"{folder}ch1_low.tfwx"
        p_high = f"{folder}ch1_high.tfwx"
        p_zero = f"{folder}ch2_zero.tfwx"

        self._upload_waveform(low_delay, p_delay, delete_first=True)
        self._upload_waveform(low_unit, p_low, delete_first=True)
        self._upload_waveform(high_unit, p_high, delete_first=True)
        self._upload_waveform(zero_unit, p_zero, delete_first=True)

        def n_rep(duration):
            return int(round(duration / self._ch1_unit_s))

        # (element, CH1 waveform, CH2 waveform, loop count)
        # element 1 CH2 = echo waveform, assigned in _set_tau()
        elements = [
            (1, p_delay, None, 1),
            (2, p_high, p_zero, n_rep(self._ch1_high1_s)),
            (3, p_low, p_zero, n_rep(self._ch1_gap_s)),
            (4, p_high, p_zero, n_rep(self._ch1_high2_s)),
        ]

        for idx, wf1, wf2, loops in elements:
            self._write(f'SEQuence:ELEM{idx}:WAVeform1 "{wf1}"')
            if wf2 is not None:
                self._write(f'SEQuence:ELEM{idx}:WAVeform2 "{wf2}"')
            self._write(f"SEQuence:ELEM{idx}:LOOP:COUNt {loops}")
            if idx > 1:
                # only element 1 waits for the external trigger
                self._write(f"SEQuence:ELEM{idx}:TWAit 0")

        # last element jumps back to element 1 (waits for next trigger)
        self._write("SEQuence:ELEM4:GOTO:STATe 1")
        self._write("SEQuence:ELEM4:GOTO:INDex 1")

        # CH1 output scaling and offset
        self._write_scale_ch1()
        self._write(
            f"SEQControl:SOURce1:OFFSet {self.settings['offset']}"
        )

        self._check_error()

    # --------------------------------------------------
    # Sequence configuration (only during initialization)
    # --------------------------------------------------

    def _configure_sequence(self):

        sample_rate = float(
            self.settings["sample_rate"]
        )

        # Enter Advanced Sequence mode
        self._write("SEQControl:STOP:IMMediate")
        self._write("SEQControl:STATe ON")

        # Start a clean sequence
        self._write("SEQuence:NEW")
        self._write("SEQControl:RMODe SEQuence")

        # 4 sequence elements (element 1 = echo, 2-4 = CH1 gate pattern)
        self._write("SEQuence:LENGth 4")

        self._write(
            f"SEQControl:SRATe {sample_rate}"
        )

        # CH2 output scaling: sets the pulse voltage (pulse_v)
        self._write_scale()

        self._write(
            f"SEQControl:SOURce2:OFFSet "
            f"{self.settings['offset']}"
        )

        # Element 1 waits for the external trigger (1 kHz repetition)
        self._write(
            f"TRIGger:SEQuence:SLOPe {self.settings['trig_slope']}"
        )
        self._write("SEQuence:ELEM1:TWAit 1")
        self._write("SEQuence:ELEM1:TWAit:EVENt EXT")

        # Element 1 no longer jumps to itself: the jump back to element 1
        # is done by element 4 (see _configure_ch1)
        self._write("SEQuence:ELEM1:GOTO:STATe 0")

        self._check_error()

        # Information only: AFG amplitude and load impedance setting
        for query in ("SOURce2:VOLTage:AMPLitude?", "OUTPut2:IMPedance?"):
            try:
                print(query, self.afg.query(query).strip())
            except Exception:
                pass

        # no echo waveform yet: the first one is loaded by _set_tau()
        self._current_wf = None
        self._wf_toggle = 0

        # CH1 gate sequence + idle CH2 waveforms for elements 2-4
        self._configure_ch1()

    # --------------------------------------------------
    # Delay: build, upload, store, import, assign
    # --------------------------------------------------

    def _set_tau(self, tau_s):

        step = 1.0 / float(self.settings["sample_rate"])

        n_delay = int(round(float(tau_s) / step))

        n_pi2 = int(self.settings["pi2_samples"])
        n_pi = int(self.settings["pi_samples"])

        total = 2 * n_pi2 + n_pi + 2 * n_delay
        max_total = int(
            float(self.settings["max_seq_us"]) * 1e-6 / step
        )

        if n_delay < 1:
            raise ValueError(
                "Requested free-evolution delay is too short "
                f"(minimum {step * 1e9:.0f} ns)."
            )

        if total > max_total:
            raise ValueError(
                f"Sequence of {total * step * 1e6:.2f} us exceeds the "
                f"{self.settings['max_seq_us']:g} us limit: "
                f"tau must stay below "
                f"{(max_total - 2 * n_pi2 - n_pi) / 2 * step * 1e6:.2f} us."
            )

        # The echo must fit in element 1 (= CH1 delay of 25 us)
        n_ch1_delay = self._ch1_delay_samples()

        if total > n_ch1_delay:
            raise ValueError(
                f"Echo sequence of {total * step * 1e6:.2f} us does not fit "
                f"in the {self._ch1_delay_s * 1e6:.0f} us CH1 delay element: "
                f"tau must stay below "
                f"{(n_ch1_delay - 2 * n_pi2 - n_pi) / 2 * step * 1e6:.2f} us."
            )

        period = 1.0 / float(self.settings["rep_rate"])

        if total * step >= period:
            raise ValueError(
                "Sequence is longer than the trigger period."
            )

        codes = self._to_codes(self._build_waveform(n_delay))

        # Alternate between two file names, so that the file being
        # replaced is never the one currently assigned.
        self._wf_toggle = 1 - self._wf_toggle
        path = (
            f"{self.settings['wf_folder']}spin_echo_{self._wf_toggle}.tfwx"
        )

        # 1) samples -> edit memory 1
        self.afg.write_binary_values(
            "DATA:DATA EMEMory1,",
            codes,
            datatype="H",
            is_big_endian=bool(self.settings["big_endian"]),
        )
        self._wait_opc()

        # 2) edit memory -> file in the AFG internal memory
        self._write(f'MMEMory:STORe:TRACe EMEMory1,"{path}"')
        self._wait_opc()

        # 3) file -> waveform list -> sequence entry 1 (CH2)
        self._write(f'WLISt:WAVeform:IMPort "{path}"')
        self._wait_opc()
        self._write(f'SEQuence:ELEM1:WAVeform2 "{path}"')

        self._check_error()

        # 4) remove the previous waveform from the list (best effort)
        previous = self._current_wf
        self._current_wf = path

        if previous is not None and previous != path:
            try:
                self._write(f'WLISt:WAVeform:DELete "{previous}"')
                self._wait_opc()
                self._clear_errors()
            except Exception:
                pass

        self._last_valid_value = n_delay * step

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

                self._write("OUTP1 ON")
                self._write("OUTP2 ON")
                self._write("SEQControl:RUN:IMMediate")

                print("Spin echo sequence running")

            else:
                self._write("OUTP1 OFF")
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

            # Build and load the new waveform
            self._set_tau(tau)

            # Restart (waits for the next external trigger)
            self._write("SEQControl:RUN:IMMediate")

            print(
                f"Spin echo delay = {self._last_valid_value * 1e6:.6f} us"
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

        return getattr(
            self,
            "_last_valid_value",
            10e-6
        )

    # --------------------------------------------------
    # Settings
    # --------------------------------------------------

    def commit_settings(self, param):

        if param.name() in ("pulse_v", "fs_at_100"):

            try:
                self._write_scale()
                self._check_error()
            except Exception as e:
                print("Output scale error:", e)

        if param.name() in ("ch1_v", "fs1_at_100"):

            try:
                self._write_scale_ch1()
                self._check_error()
            except Exception as e:
                print("CH1 output scale error:", e)

        if param.name() == "on":

            if param.value():

                self._write("OUTP1 ON")
                self._write("OUTP2 ON")

                # Start sequence if it has stopped
                self._write("SEQControl:RUN:IMMediate")

            else:

                self._write("SEQControl:STOP:IMMediate")
                self._write("OUTP1 OFF")
                self._write("OUTP2 OFF")

    # --------------------------------------------------
    # Stop and close
    # --------------------------------------------------

    def stop_motion(self):

        try:

            self._write("SEQControl:STOP:IMMediate")

            self._write("OUTP1 OFF")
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