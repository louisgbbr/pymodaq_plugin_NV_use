from pymodaq.control_modules.move_utility_classes import (
    DAQ_Move_base,
    comon_parameters_fun,
    DataActuator,
    main,
)
from qtpy.QtCore import QThread


class DAQ_Move_Hand_Move(DAQ_Move_base):

    is_multiaxes = False
    _axis_names = ['Manual']
    _controller_units = 'a.u.'
    _epsilon = 1e-6

    params = []
    params += comon_parameters_fun(
        is_multiaxes=False,
        axis_names=['Manual'],
        epsilon=1e-6
    )

    def ini_attributes(self):
        self.controller = None

    def ini_stage(self, controller=None):
        self.initialized_state = True
        return "Manual move plugin", True

    def commit_settings(self, param):
        pass

    def get_actuator_value(self):
        return DataActuator(data=self.current_value)

    def move_abs(self, value):

        if hasattr(value, "value"):
            value = value.value()

        print("\n====================")
        print(f"MANUAL MOVE TO {value}")
        print("====================")

        QThread.msleep(1500)

        print("Acquire/adjust manually now...")

        QThread.msleep(1500)

        self.current_value = value

        print("Move done\n")

        self.move_done_signal.emit(
            DataActuator(data=value)
        )

    def move_rel(self, value):
        self.move_abs(self.current_value + value)

    def move_home(self):
        self.move_abs(0)

    def stop_motion(self):
        pass

    def close(self):
        pass


if __name__ == "__main__":
    main(__file__)