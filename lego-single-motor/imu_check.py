"""Print Double Motor IMU readings with the motors OFF, so you can see what the
sensor does on its own. Hold the robot, then try:
  1. sit it still                     -> everything should stay nearly constant
  2. rotate it flat about vertical    -> only the yaw column should change
  3. rock it side to side / tip it    -> pitch / roll change, yaw should not
Change YAW_FACE until step 2 moves yaw and steps 1 and 3 leave it alone.
Ctrl-C to quit.
"""

import time

import legoeducation as le

YAW_FACE = le.DEVICE_FACE_TOP
SAMPLE_TIME = 0.25


def main() -> int:
    robot = le.DoubleMotor()
    robot.connect()
    if not robot.connected:
        print("Could not connect to a Double Motor.")
        return 1
    robot.imu_set_yaw_face(YAW_FACE)
    time.sleep(0.3)
    robot.imu_reset_yaw_axis(0)
    try:
        while True:
            i = robot.imu_device
            print(f"yaw {i.yaw:>5}  pitch {i.pitch:>5}  roll {i.roll:>5}   "
                  f"gyro x{i.gyroscopeX:>6} y{i.gyroscopeY:>6} z{i.gyroscopeZ:>6}")
            time.sleep(SAMPLE_TIME)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            robot.disconnect()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
