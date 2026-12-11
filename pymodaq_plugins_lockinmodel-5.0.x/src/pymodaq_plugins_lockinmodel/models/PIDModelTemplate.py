"""
PyMoDAQ PID model for phase locking with:

Detector:
    DPO7254 viewer plugin

Input:
    FFT_phase (rad)

Actuator:
    Keysight N5183B phase actuator

PID variable:
    Phase (rad)

Output:
    Relative phase correction (deg)
"""

import numpy as np
from typing import List
from pymodaq.extensions.pid.utils import (PIDModelGeneric,DataToActuatorPID,main,
)
from pymodaq_data.data import (DataToExport,DataCalculated,)

#from pymodaq.utils.data import DataActuator
from pymodaq.utils.data import DataActuator

# ---------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------

def wrap_phase(phi):
    """
    Wrap phase to [-pi, pi]
    """
    return np.angle(np.exp(1j * phi))


# ---------------------------------------------------------
# PID MODEL
# ---------------------------------------------------------

class PhaseLockPID(PIDModelGeneric):

    # PID coefficients
    #
    # Start conservative
    #
    konstants = dict(
        kp=0.1,
        ki=0.02,
        kd=0.0
    )

    # PID output limits
    #
    # degrees sent to RF generator
    #
    limits = dict(
        max=dict(
            state=True,
            value=20
        ),
        min=dict(
            state=True,
            value=-20
        ),
    )


    # -----------------------------------------------------
    # PID configuration
    # -----------------------------------------------------

    Nsetpoints = 1
    setpoint_ini = [0.0 ]
    PHASE_TOLERANCE = 0.1   # rad (~5.7 degrees)
    setpoints_names = ["N5183B_phase"]
    actuators_name = ["N5183B_phase"]
    detectors_name = ["DPO7254"]
    params = []


    # -----------------------------------------------------
    # Init
    # -----------------------------------------------------

    def __init__(self, pid_controller):
        
        super().__init__(pid_controller)


    def ini_model(self):
        print("===== PID MODEL START =====")

        super().ini_model()
        print("Model attributes:")
        for key in self.__dict__:
            print(key, "=", self.__dict__[key])

        print("PID controller attributes:")
        for key in dir(self.pid_controller):
            if "act" in key.lower() or "move" in key.lower():
                print("   ", key)

        print("===== PID MODEL END =====")
        # Detector -> PID
    # -----------------------------------------------------
    def extract_fft_phase(self, measurements):

        # First try direct access
        phase_data = measurements.get_data_from_name("FFT_phase")

        if phase_data is not None:
            return float(phase_data.data[0][0]+np.pi) # in accordance with DPO's phase

        # Recursive search
        for data in measurements.data:

            if hasattr(data, "data"):

                # DataFromPlugins level
                if getattr(data, "name", "") == "FFT_phase":
                    return float(data.data[0][0])

                # Nested DataToExport level
                if isinstance(data.data, list):
                    for child in data.data:
                        if getattr(child, "name", "") == "FFT_phase":
                            return float(child.data[0][0])

        raise ValueError(
            "FFT_phase not found in PID measurements"
        )

    def convert_input(self, measurements):

        phase = self.extract_fft_phase(measurements)

        phase = np.angle(np.exp(1j*phase))+np.pi
        print(measurements)
        tol = self.PHASE_TOLERANCE

        if abs(phase) < tol:
            phase = 0.0
        else:
            phase = np.sign(phase)*(abs(phase)-tol)
        print("Phase =", phase)
        print(np.array([phase]))
        print(np.array([phase]).shape)
        return DataToExport(
            "PID input",
            data=[
                DataCalculated(
                    "Phase",
                    data=[np.array([phase])]
                )
            ]
        )
        
    # -----------------------------------------------------
    # PID -> actuator
    # -----------------------------------------------------

    def convert_output(self, outputs, dt, stab=True):
        phase_correction_rad = outputs[0]
        phase_correction_deg = np.rad2deg(phase_correction_rad)

        print(f"PID output = {phase_correction_rad:.3f} rad "
            f"({phase_correction_deg:.3f} deg)")

        return DataToActuatorPID("PID phase correction",mode="rel",
                                 data=[DataActuator(self.actuators_name[0], data=outputs[0])])



# ---------------------------------------------------------
# Standalone test
# ---------------------------------------------------------

if __name__ == "__main__":

    main(
        "PhaseLockPID.xml"
    )