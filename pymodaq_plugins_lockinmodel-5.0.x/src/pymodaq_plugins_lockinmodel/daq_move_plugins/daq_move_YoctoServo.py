
#you should pip install yoctopuce :)

from typing import Union, List, Dict

from pymodaq.control_modules.move_utility_classes import (
    DAQ_Move_base, comon_parameters_fun, main, DataActuatorType, DataActuator,
)
from pymodaq_utils.utils import ThreadCommand
from pymodaq_gui.parameter import Parameter

from yoctopuce.yocto_api import YAPI, YRefParam
from yoctopuce.yocto_servo import YServo
import threading


class DAQ_Move_YoctoServo(DAQ_Move_base):
    """
    Two-axis (or more) actuator plugin driving several channels of the same
    Yocto-Servo module. User-facing positions are in degrees (-45..+45);
    internally converted to the servo's native -1000..1000 counts.
    """

    is_multiaxes = True
    axes_names = [
        'servo1',
        'servo2',
        'servo3',
        'servo4',
        'servo5'
    ]
    _axis_names: Union[List[str], Dict[str, int]] = ['servo1', 'servo2', 'servo3', 'servo4', 'servo5']
    _controller_units: Union[str, List[str]] = '°'
    _epsilon: Union[float, List[float]] = 2  # degrees
    data_actuator_type = DataActuatorType['DataActuator']

    # --- mechanical calibration: raw counts <-> degrees ---
    RAW_FULL_SCALE = 1000     # servo native units at full deflection
    ANGLE_FULL_SCALE = 45.0   # degrees at full deflection
    COUNTS_PER_DEGREE = RAW_FULL_SCALE / ANGLE_FULL_SCALE

    params = [
        {'title': 'Hub address:', 'name': 'hub', 'type': 'str', 'value': 'usb',
         'tip': '"usb" or the IP/hostname of a YoctoHub-Ethernet/Wireless'},
        {'title': 'Module serial:', 'name': 'serial', 'type': 'str',
         'value': 'SERVORC1-2D2D5A',
         'tip': 'Serial number of the Yocto-Servo module (shared by all axes).'},
        {'title': 'Move duration (ms):', 'name': 'move_duration', 'type': 'int',
         'value': 300, 'limits': (0, 10000)},
    ] + comon_parameters_fun(is_multiaxes, axis_names=_axis_names, epsilon=_epsilon)

    def ini_attributes(self):
        self.controller: dict = None  # {axis_name: YServo} once initialized

    @classmethod
    def _deg_to_raw(cls, deg: float) -> int:
        raw = int(round(deg * cls.COUNTS_PER_DEGREE))
        return max(-cls.RAW_FULL_SCALE, min(cls.RAW_FULL_SCALE, raw))

    @classmethod
    def _raw_to_deg(cls, raw: float) -> float:
        return raw / cls.COUNTS_PER_DEGREE

    _yapi_lock = threading.Lock()

    def get_actuator_value(self):
        with self._yapi_lock:
            raw_pos = self.controller[self.axis_name].get_position()
        deg = self._raw_to_deg(raw_pos)
        pos = DataActuator(data=deg)

        #☺print(f"axis={self.axis_name} "f"read={deg:.3f} "f"current={self.current_position.value() if self.current_position is not None else None} "f"target={self.target_value.value() if hasattr(self,'target_value') else None}")
        
        return self.get_position_with_scaling(pos)

    def close(self):
        if self.is_master and self.controller is not None:
            try:
                with self._yapi_lock:
                    for servo in self.controller.values():
                        servo.set_enabled(False)
            finally:
                with self._yapi_lock:
                    YAPI.FreeAPI()

    def ini_stage(self, controller=None):
        if self.is_master:
            with self._yapi_lock:
                errmsg = YRefParam()
                if YAPI.RegisterHub(self.settings['hub'], errmsg) != YAPI.SUCCESS:
                    raise RuntimeError('Cannot contact YoctoPuce hub: ' + errmsg.value)

                serial = self.settings['serial'].strip()
                servos = {}
                for name in self._axis_names:
                    target = f'{serial}.{name}' if serial else name
                    servo = YServo.FindServo(target)
                    if servo is None or not servo.isOnline():
                        raise RuntimeError(f'Yocto servo channel "{name}" not found or not online.')
                    servo.set_enabled(True)
                    servos[name] = servo
            new_controller = servos
        else:
            new_controller = None

        self.controller = self.ini_stage_init(old_controller=controller,
                                               new_controller=new_controller)
        info = f'Yocto servo axis "{self.axis_name}" ready'
        return info, True
    """
    def move_abs(self, value: DataActuator):
        print("MOVE_ABS:", value.value())
        value = self.check_bound(value)
        self.target_value = value
        value = self.set_position_with_scaling(value)
        raw = self._deg_to_raw(value.value())
        with self._yapi_lock:
            self.controller[self.axis_name].move(raw, self.settings['move_duration'])
            print("TARGET =", self.target_value.value())
        self.emit_status(ThreadCommand('Update_Status', [f'{self.axis_name} moving to absolute position']))
    """

    def move_abs(self, value: DataActuator):
        print("MOVE_ABS:", value.value())
        value = self.check_bound(value)
        value = self.set_position_with_scaling(value)

        self.target_value = value

        raw = self._deg_to_raw(value.value())

        with self._yapi_lock:
            self.controller[self.axis_name].move(
                raw,
                self.settings['move_duration']
            )
        print("target_value =", self.target_value.value())
        self.emit_status(
            ThreadCommand(
                "move_done",
                [value.value()]
            )
        )

        self.emit_status(
            ThreadCommand(
                "Update_Status",
                [f"{self.axis_name} moved to {value.value():.3f}°"]
            )
        )


    def move_rel(self, value: DataActuator):
        # Compute the new absolute target
        target = self.check_bound(self.current_position + value)

        # Reuse the absolute move implementation
        self.move_abs(target)

        self.emit_status(
            ThreadCommand(
                'Update_Status',
                [f'{self.axis_name} moving to relative position']
            )
        )

    def move_home(self):
        self.target_value = DataActuator(data=0)
        with self._yapi_lock:
            self.controller[self.axis_name].move(0, self.settings['move_duration'])
        self.emit_status(ThreadCommand('Update_Status', [f'{self.axis_name} moving home']))

    def stop_motion(self):
        servo = self.controller[self.axis_name]
        with self._yapi_lock:
            servo.set_enabled(False)
            servo.set_enabled(True)


if __name__ == '__main__':
    main(__file__)