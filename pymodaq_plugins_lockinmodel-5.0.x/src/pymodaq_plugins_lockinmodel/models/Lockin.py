import numpy as np
from scipy import signal
import time

from pymodaq.extensions.data_mixer.model import DataMixerModel

from pymodaq_data.data import DataToExport, DataWithAxes, DataCalculated, DataDim
from pymodaq_gui.parameter import Parameter



class DataMixerLockin(DataMixerModel):

    params = [ {'title': 'Frequency', 'name':'liFreq', 'type':'float', 'value':1000, 'suffix':'Hz', 'visible':True},
              {'title': 'Phase', 'name': 'liPhase', 'type': 'slide', 'value': 1.5, 'suffix': rf'pi rad', 'visible': True, 'min':0, 'max':2},
              {'title': 'Integration range', 'name': 'liTime', 'type': 'slide', 'value': 100, 'suffix': '%', 'visible': True, 'min':1, 'max':100},
               {'title': 'Reference wave', 'name': 'refWave', 'type': 'list', 
                'limits': ['Sine', 'Square', 'Square Gated'], 'value': 'Sine'},
                {'title': 'Gate Width', 'name': 'gateWidth', 'type': 'slide', 'value': 100, 
                'suffix': '%', 'visible': True,'min': 1, 'max': 100, 'tip': 'Percentage of the half-period to keep'},
            {'title': 'Sampling rate', 'name': 'SamplingRate', 'type': 'float', 'value': 1, 'suffix': 'MHz',
                         'visible': True},
            {'title': 'High freq cutoff', 'name': 'cutoffFreq', 'type': 'float', 'value': 0, 'suffix': 'Hz',
                'visible': True, 'tip': 'Low-pass filter cutoff applied to the raw trace before all '
                                        'processing (zero-phase Butterworth). Set to 0 to disable filtering.'},
               {'title': 'Show traces', 'name': 'ShowTraces', 'type': 'bool', 'value': False,
                'visible': True},
                {'title': 'Smooth enveloppe', 'name': 'SmoothEnveloppe', 'type': 'bool', 'value': False,
                'visible': True},

               {'title': 'Outputs', 'name': 'Outputs', 'type': 'group', 'expanded': False, 'children': [
                   {'title': 'X', 'name': 'X', 'type': 'bool', 'value': True,
                    'visible': True},
                   {'title': 'Y', 'name': 'Y', 'type': 'bool', 'value': False,
                    'visible': True},
                   {'title': 'R', 'name': 'R', 'type': 'bool', 'value': False,
                    'visible': True},
                   {'title': 'Theta', 'name': 'Theta', 'type': 'bool', 'value': False,
                    'visible': True},
               ]},

               {'title': 'Second reference', 'name': 'dualRef', 'type': 'bool', 'value': False,
                'visible': True, 'tip': 'When enabled, the trace is additionally demodulated with a second '
                                        'reference wave (own phase and gate width below), producing a second '
                                        'set of outputs. Frequency, integration range, sampling rate and all '
                                        'other settings stay shared between the two.'},
               {'title': 'Ref 2 settings', 'name': 'ref2', 'type': 'group', 'expanded': True, 'visible': True,
                'children': [
                    {'title': 'Phase', 'name': 'liPhase2', 'type': 'slide', 'value': 1.5, 'suffix': rf'pi rad',
                     'visible': True, 'min': 0, 'max': 2},
                    {'title': 'Gate Width', 'name': 'gateWidth2', 'type': 'slide', 'value': 100,
                     'suffix': '%', 'visible': True, 'min': 1, 'max': 100,
                     'tip': 'Percentage of the half-period to keep, for the second reference wave'},
                ]},
               ]

    index_max = 100000

    def ini_model(self):
        pass

    def update_settings(self, param: Parameter):
        if param.name() == 'X':
            if param.value() == True:
                self.settings.child('Outputs', 'Y').setValue(False)
                self.settings.child('Outputs', 'R').setValue(False)
                self.settings.child('Outputs', 'Theta').setValue(False)
        if param.name() == 'Y':
            if param.value() == True:
                self.settings.child('Outputs', 'X').setValue(False)
                self.settings.child('Outputs', 'R').setValue(False)
                self.settings.child('Outputs', 'Theta').setValue(False)
        if param.name() == 'R':
            if param.value() == True:
                self.settings.child('Outputs', 'X').setValue(False)
                self.settings.child('Outputs', 'Y').setValue(False)
                self.settings.child('Outputs', 'Theta').setValue(False)
        if param.name() == 'Theta':
            if param.value() == True:
                self.settings.child('Outputs', 'X').setValue(False)
                self.settings.child('Outputs', 'Y').setValue(False)
                self.settings.child('Outputs', 'R').setValue(False)

    # -------------------------
    # High-frequency cutoff (low-pass) filter for the raw trace
    # -------------------------
    def apply_lowpass_filter(self, trace):
        """
        Zero-phase Butterworth low-pass filter applied to the raw trace,
        BEFORE it is handed to the existing (unchanged) processing pipeline.

        Controlled by the 'cutoffFreq' setting (Hz). Set to 0 to disable
        filtering entirely -- trace is returned untouched.
        """
        cutoff = self.settings.child('cutoffFreq').value()
        if cutoff is None or cutoff <= 0:
            return trace

        fs = self.settings.child('SamplingRate').value() * 1e6  # MHz -> Hz
        nyquist = fs / 2

        if cutoff >= nyquist:
            # cutoff at/above Nyquist would have no effect (or error out) -- skip filtering
            return trace

        b, a = signal.butter(N=4, Wn=cutoff / nyquist, btype='low')
        return signal.filtfilt(b, a, trace)

    def process_dte(self, dte: DataToExport):

        def arr(x):
            return np.atleast_1d(x)

        # -------------------------
        # Shared settings (identical for both references)
        # -------------------------
        ref_type = self.settings.child('refWave').value()
        freq = self.settings.child('liFreq').value()
        outputs = self.settings.child('Outputs')

        # -------------------------
        # Reference-specific settings
        # -------------------------
        phase1 = self.settings.child('liPhase').value() * np.pi
        gate1 = self.settings.child('gateWidth').value()

        dual_ref = self.settings.child('dualRef').value()
        phase2 = self.settings.child('ref2', 'liPhase2').value() * np.pi
        gate2 = self.settings.child('ref2', 'gateWidth2').value()

        # -------------------------
        # Reference wave (for display)
        # -------------------------
        base_trace = dte.data[0].data[0]

        def make_reference_wave(phase, gate_width):
            if ref_type == 'Sine':
                return self.sine_wave(base_trace, freq, phase)
            elif ref_type == 'Square':
                return self.square_wave(base_trace, freq, phase)
            elif ref_type == 'Square Gated':
                return self.square_gated_wave(base_trace, freq, phase, gate_width)

        # -------------------------
        # Full per-reference processing pipeline (unchanged logic, just
        # parameterized by phase / gate_width / a label suffix so it can be
        # run once for the primary reference and, optionally, once more for
        # the second reference)
        # -------------------------
        def run_pipeline(phase, gate_width, label_suffix):

            data1D, data0D = [], []
            total0D, I_Pa0D, N_Pd_lr0D = [], [], []
            perpulse1D, perpulse_raw1D, trace_resh_1D = [], [], []

            labels1D, labels0D = [], []
            labeltot0D, label_Pa_0D, label_N_Pd_lr0D = [], [], []
            labelpulse1D, labelpulse_raw1D, labeltrace_resh1D = [], [], []

            # -------------------------
            # Helper: reference amplitude for normalization
            # -------------------------
            def get_Rref_scalar(trace, freq, phase, index_max):
                """
                Returns a scalar reference amplitude for normalization (I_Pa).
                For Sine and Square Gated: mean of the raw trace (DC level / total light).
                For Square: integral of |ref| * signal (modulus demodulation).
                """
                if ref_type in ['Sine', 'Square', 'Square Gated']:
                    return self.multiply_with_ref_wave_modulus(trace, freq, phase, index_max, gate_width)

            # -------------------------
            # Helper: per-pulse normalization (symmetrized)
            # -------------------------
            def per_pulse_normalization(pp):
                """
                pp: 1-D array of per-pulse lock-in values (interleaved A, B, A, B …).
                Returns the symmetrized normalized difference averaged over all pulse pairs.
                """
                pp = np.asarray(pp)
                B = pp[1::2]
                A = pp[0::2]
                n = min(len(B), len(A))
                B = B[:n]
                A = A[:n]
                Bi  = B[:-1]
                Ai  = A[:-1]
                Ai1 = A[1:]
                norm = (B + A) / (B - A)

                return np.mean(norm)

            # -------------------------
            # Helper: store per-pulse 1D arrays
            # -------------------------
            def store_pulse(pulse, pulse_raw, trace_pp, label):
                perpulse1D.append(arr(pulse))
                labelpulse1D.append(label)

                perpulse_raw1D.append(arr(pulse_raw))
                labelpulse_raw1D.append(label)

                trace_resh_1D.append(arr(trace_pp))
                labeltrace_resh1D.append(label)

            # -------------------------
            # Helper: store normalized 0D outputs
            # -------------------------
            def normalize(sig_value, ref_value, label, i):
                """
                sig_value : scalar lock-in output (X, Y, R, or Theta).
                ref_value : scalar reference amplitude (I_Pa).
                Appends I_NPd = sig / ref and I_Pa = ref.
                """
                norm = np.divide(
                    arr(sig_value), arr(ref_value),
                    out=np.zeros_like(arr(sig_value), dtype=float),
                    where=arr(ref_value) != 0
                )
                total0D.append(norm)
                labeltot0D.append(f'{label} I_NPd{i}{label_suffix}')

                I_Pa0D.append(arr(ref_value))
                label_Pa_0D.append(f'{label} I_Pa{i}{label_suffix}')

            # -------------------------
            # Loop over traces
            # -------------------------
            for i, trace in enumerate(dte.data[0].data, start=1):

                # High-frequency cutoff applied here -- everything below this line
                # is completely unchanged and now simply operates on the filtered trace.
                trace = self.apply_lowpass_filter(trace)

                Npts = trace.shape[0]
                index_max = int(self.settings.child('liTime').value() * 0.01 * Npts)

                labels1D.append(f'Signal {i}{label_suffix}')

                # Precompute lock-in components (always needed for R / Theta)
                X = self.multiply_with_ref_wave_and_integrate(trace, freq, phase,            index_max, gate_width)
                Y = self.multiply_with_ref_wave_and_integrate(trace, freq, phase + np.pi/2,  index_max, gate_width)

                # =========================================================
                # X
                # =========================================================
                if outputs.child('X').value():

                    data0D.append(arr(X))
                    labels0D.append(f'X{i} I_Pd{label_suffix}')

                    Xp, Xpp, trace_pp = self.multiply_with_ref_wave_and_integrate_per_pulse(
                        trace, freq, phase, index_max, gate_width
                    )
                    store_pulse(Xp, Xpp, trace_pp, f'X per pulse {i}{label_suffix}')

                    norm_pp = per_pulse_normalization(Xpp)
                    N_Pd_lr0D.append(arr(norm_pp))
                    label_N_Pd_lr0D.append(f'X{i} per pulse norm symmetrize{label_suffix}')

                    Xref = get_Rref_scalar(trace, freq, phase, index_max)
                    normalize(X, Xref, 'X', i)

                # =========================================================
                # Y
                # =========================================================
                if outputs.child('Y').value():

                    data0D.append(arr(Y))
                    labels0D.append(f'Y{i} I_Pd{label_suffix}')

                    Yp, Ypp, trace_pp = self.multiply_with_ref_wave_and_integrate_per_pulse(
                        trace, freq, phase + np.pi/2, index_max, gate_width
                    )
                    store_pulse(Yp, Ypp, trace_pp, f'Y per pulse {i}{label_suffix}')

                    norm_pp = per_pulse_normalization(Ypp)
                    N_Pd_lr0D.append(arr(norm_pp))
                    label_N_Pd_lr0D.append(f'Y{i} per pulse norm symmetrize{label_suffix}')

                    Yref = get_Rref_scalar(trace, freq, phase + np.pi/2, index_max)
                    normalize(Y, Yref, 'Y', i)

                # =========================================================
                # R
                # =========================================================
                if outputs.child('R').value():

                    R = np.sqrt(X**2 + Y**2)

                    data0D.append(arr(R))
                    labels0D.append(f'R{i} I_Pd{label_suffix}')

                    # Per-pulse X and Y components
                    Xp, Xpp, trace_pp_x = self.multiply_with_ref_wave_and_integrate_per_pulse(
                        trace, freq, phase, index_max, gate_width
                    )
                    Yp, Ypp, trace_pp_y = self.multiply_with_ref_wave_and_integrate_per_pulse(
                        trace, freq, phase + np.pi/2, index_max, gate_width
                    )

                    # Per-pulse R (both averaged-A-B and raw versions)
                    Rp     = np.sqrt(Xp**2  + Yp**2)   # from normalized A-B pairs
                    Rp_raw = np.sqrt(Xpp**2 + Ypp**2)   # from raw per-pulse integrals

                    # Per-pulse I_a: quadrature sum of the two trace averages
                    trace_pp = np.sqrt(trace_pp_x**2 + trace_pp_y**2)

                    store_pulse(Rp, Rp_raw, trace_pp, f'R per pulse {i}{label_suffix}')

                    # Symmetrized per-pulse normalization on raw R pulses
                    norm_pp = per_pulse_normalization(Rp_raw)
                    N_Pd_lr0D.append(arr(norm_pp))
                    label_N_Pd_lr0D.append(f'R{i} per pulse norm symmetrize{label_suffix}')

                    # I_Pa reference: quadrature sum of X and Y references
                    if ref_type in ['Sine', 'Square Gated']:
                        # For Sine / Square Gated the reference amplitude is the mean of the trace
                        Rref = np.mean(trace)
                    else:
                        # For Square: modulus demodulation in quadrature
                        Xref = self.multiply_with_ref_wave_modulus(trace, freq, phase,           index_max, gate_width)
                        Yref = self.multiply_with_ref_wave_modulus(trace, freq, phase + np.pi/2, index_max, gate_width)
                        Rref = np.sqrt(Xref**2 + Yref**2)

                    normalize(R, Rref, 'R', i)

                # =========================================================
                # Theta
                # =========================================================
                if outputs.child('Theta').value():

                    Theta = np.arctan2(Y, X)          # standard: atan2(Y, X)

                    data0D.append(arr(Theta))
                    labels0D.append(f'Theta{i} I_Pd{label_suffix}')

                    # Per-pulse X and Y components
                    Xp, Xpp, trace_pp_x = self.multiply_with_ref_wave_and_integrate_per_pulse(
                        trace, freq, phase, index_max, gate_width
                    )
                    Yp, Ypp, trace_pp_y = self.multiply_with_ref_wave_and_integrate_per_pulse(
                        trace, freq, phase + np.pi/2, index_max, gate_width
                    )

                    # Per-pulse Theta from averaged A-B pairs
                    Theta_p     = np.arctan2(Yp,  Xp)
                    # Per-pulse Theta from raw per-pulse integrals
                    Theta_p_raw = np.arctan2(Ypp, Xpp)

                    # Per-pulse I_a: we use trace_pp_x as the signal envelope
                    # (both quadratures share the same physical trace, so either is fine)
                    trace_pp = trace_pp_x

                    store_pulse(Theta_p, Theta_p_raw, trace_pp, f'Theta per pulse {i}{label_suffix}')

                    # Symmetrized per-pulse normalization on raw Theta pulses
                    norm_pp = per_pulse_normalization(Theta_p_raw)
                    N_Pd_lr0D.append(arr(norm_pp))
                    label_N_Pd_lr0D.append(f'Theta{i} per pulse norm symmetrize{label_suffix}')

                    # I_Pa reference: same convention as R (Theta itself is dimensionless,
                    # so we normalize against the total detected intensity = mean of trace)
                    Rref = np.mean(trace)
                    normalize(Theta, Rref, 'Theta', i)

                # Raw trace
                data1D.append(arr(trace))

            # Add reference trace
            data1D.append(arr(make_reference_wave(phase, gate_width)))
            labels1D.append(f'Ref{label_suffix}')

            return {
                'data1D': data1D, 'labels1D': labels1D,
                'data0D': data0D, 'labels0D': labels0D,
                'I_Pa0D': I_Pa0D, 'label_Pa_0D': label_Pa_0D,
                'total0D': total0D, 'labeltot0D': labeltot0D,
                'N_Pd_lr0D': N_Pd_lr0D, 'label_N_Pd_lr0D': label_N_Pd_lr0D,
                'perpulse1D': perpulse1D, 'labelpulse1D': labelpulse1D,
                'perpulse_raw1D': perpulse_raw1D, 'labelpulse_raw1D': labelpulse_raw1D,
                'trace_resh_1D': trace_resh_1D, 'labeltrace_resh1D': labeltrace_resh1D,
            }

        # -------------------------
        # Run pipeline for reference 1 (always), and reference 2 (if enabled)
        # -------------------------
        res1 = run_pipeline(phase1, gate1, '')

        export_list = [
            DataCalculated('Traces',data=res1['data1D'],do_plot=self.settings.child('ShowTraces').value(),do_save=False,labels=res1['labels1D']),
            DataCalculated(
                'I_Pd',
                data=res1['data0D'],
                do_save=True,
                labels=res1['labels0D']
            ),
            DataCalculated(
                'I_Pa',
                data=res1['I_Pa0D'],
                do_save=True,
                labels=res1['label_Pa_0D']
            ),
            DataCalculated(
                'I_NPd',
                data=res1['total0D'],
                do_save=True,
                labels=res1['labeltot0D']
            ),
            DataCalculated(
                'per_pulse I',
                data=res1['perpulse_raw1D'],
                do_plot=False,
                do_save=True,
                labels=res1['labelpulse_raw1D']
            ),
        ]

        if dual_ref:
            res2 = run_pipeline(phase2, gate2, ' (ref2)')

            export_list.extend([#DataCalculated('Traces (ref2)',data=res2['data1D'],do_plot=self.settings.child('ShowTraces').value(),do_save=False,labels=res2['labels1D']),
                DataCalculated(
                    'I_Pd (ref2)',
                    data=res2['data0D'],
                    do_save=True,
                    labels=res2['labels0D']
                ),
                DataCalculated(
                    'I_Pa (ref2)',
                    data=res2['I_Pa0D'],
                    do_save=True,
                    labels=res2['label_Pa_0D']
                ),
                DataCalculated(
                    'I_NPd (ref2)',
                    data=res2['total0D'],
                    do_save=True,
                    labels=res2['labeltot0D']
                ),
                DataCalculated(
                    'per_pulse I (ref2)',
                    data=res2['perpulse_raw1D'],
                    do_plot=False,
                    do_save=True,
                    labels=res2['labelpulse_raw1D']
                ),
            ])

        new_data = DataToExport(
            'Lockin',
            data=export_list
        )

        return new_data

    # ==========================================================================
    # Wave generators and integration helpers (unchanged, now accept an
    # optional gate_width override so a second reference can use its own
    # gate width without touching the 'gateWidth' setting used by the first)
    # ==========================================================================

    def multiply_with_ref_wave_and_integrate(self, data, freq, phase, index_max, gate_width=None):
        if gate_width is None:
            gate_width = self.settings.child('gateWidth').value()

        if self.settings.child('refWave').value() == 'Sine':
            ref_wave = self.sine_wave(data, freq, phase)
            index_max_gate = index_max
        if self.settings.child('refWave').value() == 'Square':
            ref_wave = self.square_wave(data, freq, phase)
            index_max_gate = index_max
        if self.settings.child('refWave').value() == 'Square Gated':
            ref_wave = self.square_gated_wave(data, freq, phase, gate_width)
            index_max_gate = int(gate_width / 100 * index_max)
        correct_filtering=0
        return np.sum(np.multiply(data[correct_filtering:index_max-correct_filtering], ref_wave[correct_filtering:index_max-correct_filtering])) / index_max_gate

    def multiply_with_ref_wave_modulus(self, data, freq, phase, index_max, gate_width=None):
        if gate_width is None:
            gate_width = self.settings.child('gateWidth').value()

        if self.settings.child('refWave').value() == 'Sine':
            ref_wave = self.sine_wave_ref(data, freq, phase)
            index_max_gate = int(gate_width / 100 * index_max)

        if self.settings.child('refWave').value() == 'Square':
            ref_wave = self.square_wave_ref(data, freq, phase)
            index_max_gate = index_max

        if self.settings.child('refWave').value() == 'Square Gated':
            ref_wave = self.square_gated_ref(data, freq, phase, gate_width)
            index_max_gate = int(gate_width / 100 * index_max)
        correct_filtering=0

        return np.sum(np.multiply(data[correct_filtering:index_max-correct_filtering], ref_wave[correct_filtering:index_max-correct_filtering])) / index_max_gate

    def multiply_with_ref_wave_and_integrate_per_pulse(self, data, freq, phase, index_max, gate_width=None):
        ref_type = self.settings.child('refWave').value()

        if ref_type == 'Sine':
            ref_wave = self.sine_wave(data, freq, phase)
        elif ref_type == 'Square':
            ref_wave = self.square_wave(data, freq, phase)
        elif ref_type == 'Square Gated':
            if gate_width is None:
                gate_width = self.settings.child('gateWidth').value()
            ref_wave = self.square_gated_wave(data, freq, phase, gate_width)
        else:
            raise ValueError("Unknown reference wave type")

        sampling_rate = self.settings.child('SamplingRate').value()
        Npts = data.shape[0]

        Np = int(2 * Npts / (sampling_rate * 1e3))
        samples_per_pulse = index_max // Np

        multiplied = data[:index_max] * ref_wave[:index_max]

        multiplied_reshaped = multiplied[:Np * samples_per_pulse].reshape(Np, samples_per_pulse)

        Perpulse = multiplied_reshaped.mean(axis=1)

        A = Perpulse[0::2]
        B = Perpulse[1::2]

        denom = (B - A)/2
        AnB = (A+B) / denom

        return AnB[1:], Perpulse[1:], denom[1:]

    def sine_wave(self, data, freq, phase):
        fs = self.settings.child('SamplingRate').value() * 1e6
        axis = np.arange(len(data)) / fs
        signal_ = np.sin(2 * np.pi * freq * axis + phase)

        if self.settings.child('SmoothEnveloppe').value():

            edge_time = 0.05e-3           # 1 ms
            edge_samples = int(edge_time * fs)

            envelope = np.ones(len(signal_ ))

            if edge_samples > 0:
                # Gaussian width so that it reaches ~99% at the end of the edge
                sigma = edge_samples / 3

                x = np.arange(edge_samples)

                # Rising edge
                rise = np.exp(-((x - edge_samples) ** 2) / (2 * sigma ** 2))
                rise /= rise[-1]

                # Falling edge
                fall = rise[::-1]

                envelope[:edge_samples] = rise
                envelope[-edge_samples:] = fall

            return signal_ * envelope

        return signal_
    
    def sine_wave_ref(self, data, freq, phase):
        fs = self.settings.child('SamplingRate').value() * 1e6
        axis = np.arange(len(data)) / fs
        signal_ = np.sin(2 * np.pi * freq * axis + phase)

        if self.settings.child('SmoothEnveloppe').value():

            edge_time = 0.05e-3          # 1 ms
            edge_samples = int(edge_time * fs)

            envelope = np.ones(len(signal_ ))

            if edge_samples > 0:
                # Gaussian width so that it reaches ~99% at the end of the edge
                sigma = edge_samples / 3

                x = np.arange(edge_samples)

                # Rising edge
                rise = np.exp(-((x - edge_samples) ** 2) / (2 * sigma ** 2))
                rise /= rise[-1]

                # Falling edge
                fall = rise[::-1]

                envelope[:edge_samples] = rise
                envelope[-edge_samples:] = fall

            return signal_ * envelope

        return np.abs(signal_)

    def square_wave(self, data, freq, phase):
        fs = self.settings.child('SamplingRate').value() * 1e6
        axis = np.arange(len(data)) / fs
        signal_ = signal.square(t=2*np.pi*axis*freq + phase, duty=0.5)

        if self.settings.child('SmoothEnveloppe').value():

            edge_time = 0.05e-3          # 1 ms
            edge_samples = int(edge_time * fs)

            envelope = np.ones(len(signal_))

            if edge_samples > 0:
                # Gaussian width so that it reaches ~99% at the end of the edge
                sigma = edge_samples / 3

                x = np.arange(edge_samples)

                # Rising edge
                rise = np.exp(-((x - edge_samples) ** 2) / (2 * sigma ** 2))
                rise /= rise[-1]

                # Falling edge
                fall = rise[::-1]

                envelope[:edge_samples] = rise
                envelope[-edge_samples:] = fall

            return signal_ * envelope

        return signal_

    def square_wave_ref(self, data, freq, phase):
        fs = self.settings.child('SamplingRate').value() * 1e6
        axis = np.arange(len(data)) / fs
        signal_ = signal.square(t=2*np.pi*axis*freq + phase, duty=0.5)

        if self.settings.child('SmoothEnveloppe').value():

            edge_time = 0.05e-3          # 1 ms
            edge_samples = int(edge_time * fs)

            envelope = np.ones(len(signal_))

            if edge_samples > 0:
                # Gaussian width so that it reaches ~99% at the end of the edge
                sigma = edge_samples / 3

                x = np.arange(edge_samples)

                # Rising edge
                rise = np.exp(-((x - edge_samples) ** 2) / (2 * sigma ** 2))
                rise /= rise[-1]

                # Falling edge
                fall = rise[::-1]

                envelope[:edge_samples] = rise
                envelope[-edge_samples:] = fall

            return signal_ * envelope

        return np.abs(signal_)

    def square_gated_wave(self, data, freq, phase_offset, gate_percent):
        sampling_rate_hz = self.settings.child('SamplingRate').value() * 1e6
        n_points = len(data)

        t = np.arange(n_points) / sampling_rate_hz
        phase = (t * freq + phase_offset / (2 * np.pi)) % 1.0

        ref = np.zeros_like(t)
        gate_limit = (gate_percent / 100.0) * 0.5

        ref[(phase >= 0.0) & (phase < gate_limit)] = 1.0
        ref[(phase >= 0.5) & (phase < (0.5 + gate_limit))] = -1.0

        if self.settings.child('SmoothEnveloppe').value():
            edge_time = 0.05e-3  # 1 ms
            edge_samples = int(edge_time * sampling_rate_hz)

            if edge_samples > 0 and 2 * edge_samples < n_points:
                envelope = np.ones_like(ref)

                sigma = edge_samples / 3
                x = np.arange(edge_samples)

                rise = np.exp(-((x - edge_samples) ** 2) / (2 * sigma ** 2))
                rise /= rise[-1]

                envelope[:edge_samples] = rise
                envelope[-edge_samples:] = rise[::-1]

                ref *= envelope

        return ref

    def square_gated_ref(self, data, freq, phase_offset, gate_percent):
        sampling_rate_hz = self.settings.child('SamplingRate').value() * 1e6
        n_points = len(data)

        t = np.arange(n_points) / sampling_rate_hz
        phase = (t * freq + phase_offset / (2 * np.pi)) % 1.0

        ref = np.zeros_like(t)
        gate_limit = (gate_percent / 100.0) * 0.5

        ref[(phase >= 0.0) & (phase < gate_limit)] = 1.0
        ref[(phase >= 0.5) & (phase < (0.5 + gate_limit))] = 1.0

        if self.settings.child('SmoothEnveloppe').value():
            edge_time = 0.05e-3  # 1 ms
            edge_samples = int(edge_time * sampling_rate_hz)

            if edge_samples > 0 and 2 * edge_samples < n_points:
                envelope = np.ones_like(ref)

                sigma = edge_samples / 3
                x = np.arange(edge_samples)

                rise = np.exp(-((x - edge_samples) ** 2) / (2 * sigma ** 2))
                rise /= rise[-1]

                envelope[:edge_samples] = rise
                envelope[-edge_samples:] = rise[::-1]

                ref *= envelope

        return ref