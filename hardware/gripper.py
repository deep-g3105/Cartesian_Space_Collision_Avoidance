#!/usr/bin/env python3
"""
gripper.py

Open / close the Franka Hand from the command line (or from Python), through the
franka_gripper node that franka_iitgn_bringup starts when load_gripper is true
(franka_iitgn.config.yaml). No controller is needed: it talks to the gripper
node's actions / services directly, so it works next to any arm controller
(impedance_controller, joint_velocity_controller, ...).

    /NS_1/franka_gripper/move     (franka_msgs/action/Move)    width, speed
    /NS_1/franka_gripper/grasp    (franka_msgs/action/Grasp)   width, epsilon, speed, force
    /NS_1/franka_gripper/homing   (franka_msgs/action/Homing)  calibrate the finger width
    /NS_1/franka_gripper/stop     (std_srvs/srv/Trigger)       stop the current motion / release a grasp
    /NS_1/franka_gripper/joint_states                          finger positions (width = sum)

Usage (system python, ROS 2 + franka_ros2_ws sourced, bringup running):
    python3 hardware/gripper.py open                      # fully open (0.08 m)
    python3 hardware/gripper.py close                     # close with 20 N; succeeds with or without an object
    python3 hardware/gripper.py grasp --width 0.03 --force 40   # grasp an object ~3 cm wide (+-1 cm)
    python3 hardware/gripper.py move --width 0.05         # move the fingers to 5 cm (no force control)
    python3 hardware/gripper.py home                      # homing (do this once after power-up)
    python3 hardware/gripper.py stop
    python3 hardware/gripper.py width                     # print the current opening
    python3 hardware/gripper.py toggle                    # open if closed, close if open

From Python:
    from gripper import GripperClient
    g = GripperClient()          # rclpy.init() is done if needed
    g.open(); g.close(); g.shutdown()
"""

import argparse
import sys
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from franka_msgs.action import Grasp, Homing, Move

MAX_WIDTH = 0.08        # m, Franka Hand stroke
MAX_SPEED = 0.1         # m/s
MAX_FORCE = 70.0        # N (continuous force of the Franka Hand)


class GripperClient:
    def __init__(self, namespace: str = "NS_1", timeout: float = 5.0):
        if not rclpy.ok():
            rclpy.init()
        ns = "/" + namespace.strip("/") if namespace.strip("/") else ""
        base = f"{ns}/franka_gripper"
        self.node = Node("gripper_cli")
        self.timeout = timeout
        self._move = ActionClient(self.node, Move, f"{base}/move")
        self._grasp = ActionClient(self.node, Grasp, f"{base}/grasp")
        self._homing = ActionClient(self.node, Homing, f"{base}/homing")
        self._stop = self.node.create_client(Trigger, f"{base}/stop")
        self._width = None
        self.node.create_subscription(JointState, f"{base}/joint_states", self._on_state, qos_profile_sensor_data)
        self.base = base

    # ------------------------------------------------------------------ #
    def _on_state(self, msg: JointState):
        if len(msg.position) >= 2:
            self._width = float(msg.position[0] + msg.position[1])

    def width(self, wait: float = 2.0):
        """Current finger opening [m] (None if no gripper joint states arrive)."""
        t0 = time.monotonic()
        self._width = None
        while self._width is None and time.monotonic() - t0 < wait:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return self._width

    def _run(self, client: ActionClient, goal, what: str, result_timeout: float = 15.0) -> bool:
        if not client.wait_for_server(timeout_sec=self.timeout):
            print(f"[gripper] {self.base} action server not available - is the bringup running "
                  f"with load_gripper: true?")
            return False
        fut = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=self.timeout)
        handle = fut.result()
        if handle is None or not handle.accepted:
            print(f"[gripper] {what}: goal rejected")
            return False
        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self.node, res_fut, timeout_sec=result_timeout)
        if not res_fut.done():
            print(f"[gripper] {what}: no result after {result_timeout:.0f} s")
            return False
        res = res_fut.result().result
        w = self.width(0.5)
        print(f"[gripper] {what}: {'ok' if res.success else 'FAILED ' + res.error}"
              + (f" | width {100 * w:.1f} cm" if w is not None else ""))
        return bool(res.success)

    # ------------------------------------------------------------------ #
    def move(self, width: float, speed: float = 0.05) -> bool:
        """Move the fingers to `width` [m] (position control, fails if blocked by an object)."""
        g = Move.Goal()
        g.width = float(min(max(width, 0.0), MAX_WIDTH))
        g.speed = float(min(max(speed, 0.001), MAX_SPEED))
        return self._run(self._move, g, f"move to {100 * g.width:.1f} cm")

    def open(self, width: float = MAX_WIDTH, speed: float = 0.05) -> bool:
        return self.move(width, speed)

    def grasp(self, width: float, force: float = 20.0, speed: float = 0.05,
              eps_inner: float = 0.01, eps_outer: float = 0.01) -> bool:
        """Close until `force` [N] is reached; success if the final opening is within
        [width - eps_inner, width + eps_outer] (i.e. the expected object was grasped)."""
        g = Grasp.Goal()
        g.width = float(min(max(width, 0.0), MAX_WIDTH))
        g.epsilon.inner, g.epsilon.outer = float(eps_inner), float(eps_outer)
        g.speed = float(min(max(speed, 0.001), MAX_SPEED))
        g.force = float(min(max(force, 1.0), MAX_FORCE))
        return self._run(self._grasp, g, f"grasp {100 * g.width:.1f} cm with {g.force:.0f} N")

    def close(self, force: float = 20.0, speed: float = 0.05) -> bool:
        """Close fully with `force` [N]; succeeds whether or not something is in between."""
        return self.grasp(0.0, force, speed, eps_inner=0.0, eps_outer=MAX_WIDTH)

    def home(self) -> bool:
        return self._run(self._homing, Homing.Goal(), "homing", result_timeout=30.0)

    def stop(self) -> bool:
        if not self._stop.wait_for_service(timeout_sec=self.timeout):
            print(f"[gripper] {self.base}/stop service not available")
            return False
        fut = self._stop.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=self.timeout)
        ok = fut.result() is not None and fut.result().success
        print(f"[gripper] stop: {'ok' if ok else 'FAILED'}")
        return ok

    def shutdown(self):
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser(description="Open / close the Franka Hand (franka_gripper actions)")
    ap.add_argument("command", choices=["open", "close", "grasp", "move", "home", "stop", "width", "toggle"])
    ap.add_argument("--width", type=float, default=None,
                    help="m; open: opening (default 0.08), grasp: expected object width, move: target width")
    ap.add_argument("--force", type=float, default=20.0, help="N, close / grasp (default 20, max 70)")
    ap.add_argument("--speed", type=float, default=0.05, help="m/s (default 0.05, max 0.1)")
    ap.add_argument("--epsilon", type=float, default=0.01, help="m, grasp tolerance on the object width")
    ap.add_argument("--namespace", default="NS_1", help="robot namespace of the bringup (default NS_1)")
    args = ap.parse_args()

    if args.command in ("grasp", "move") and args.width is None:
        ap.error(f"{args.command} needs --width")

    g = GripperClient(args.namespace)
    try:
        if args.command == "open":
            ok = g.open(MAX_WIDTH if args.width is None else args.width, args.speed)
        elif args.command == "close":
            ok = g.close(args.force, args.speed)
        elif args.command == "grasp":
            ok = g.grasp(args.width, args.force, args.speed, args.epsilon, args.epsilon)
        elif args.command == "move":
            ok = g.move(args.width, args.speed)
        elif args.command == "home":
            ok = g.home()
        elif args.command == "stop":
            ok = g.stop()
        elif args.command == "toggle":
            w = g.width()
            if w is None:
                print("[gripper] no joint states on " + g.base + "/joint_states")
                ok = False
            else:
                ok = g.close(args.force, args.speed) if w > MAX_WIDTH / 2 else g.open(speed=args.speed)
        else:
            w = g.width()
            print(f"[gripper] width {100 * w:.2f} cm" if w is not None
                  else "[gripper] no joint states on " + g.base + "/joint_states")
            ok = w is not None
    except KeyboardInterrupt:
        g.stop()
        ok = False
    finally:
        g.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
