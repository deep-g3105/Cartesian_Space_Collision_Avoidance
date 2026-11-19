#!/usr/bin/env python3
"""
fake_aruco_marker.py

Test publisher for joint_space_dynamic_oa_node.py when no camera is running: publishes the
marker of the hw_config object (DYN_MARKER_TOPIC, DYN_MARKER_MSG) moving sinusoidally around
DYN_INITIAL_POS (DYN_SIM_AMPLITUDE, DYN_SIM_FREQUENCY), in the robot base frame
(set DYN_MARKER_IN_BASE_FRAME = True while testing with this).

    python3 hardware/joint_space/fake_aruco_marker.py [--rate 30] [--still]
    python3 hardware/joint_space/fake_aruco_marker.py --frequency 0.16 --amplitude 0 0.2 0   # faster
Peak speed of the object = 2 pi * frequency * amplitude (default 2 pi * 0.08 * 0.20 = 0.10 m/s).
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (PROJECT_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import hw_config as cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=30.0, help="Hz (a camera: ~30)")
    ap.add_argument("--still", action="store_true", help="publish DYN_INITIAL_POS without motion")
    ap.add_argument("--frequency", type=float, default=cfg.DYN_SIM_FREQUENCY,
                    help=f"Hz, back-and-forth cycles per second (default DYN_SIM_FREQUENCY = {cfg.DYN_SIM_FREQUENCY})")
    ap.add_argument("--amplitude", type=float, nargs=3, default=list(cfg.DYN_SIM_AMPLITUDE), metavar=("AX", "AY", "AZ"),
                    help=f"m per axis (default DYN_SIM_AMPLITUDE = {list(cfg.DYN_SIM_AMPLITUDE)})")
    args = ap.parse_args()

    import rclpy
    from geometry_msgs.msg import PointStamped, PoseStamped
    rclpy.init()
    node = rclpy.create_node("fake_aruco_marker")
    Msg = PointStamped if cfg.DYN_MARKER_MSG == "point" else PoseStamped
    pub = node.create_publisher(Msg, cfg.DYN_MARKER_TOPIC, 10)
    c = np.asarray(cfg.DYN_INITIAL_POS, float)
    a = np.zeros(3) if args.still else np.asarray(args.amplitude, float)
    offset = np.asarray(cfg.DYN_MARKER_OFFSET, float)
    print(f"[fake marker] {cfg.DYN_MARKER_TOPIC} ({Msg.__name__}) at {args.rate:.0f} Hz, object centre "
          f"{c} +- {a} m, {args.frequency} Hz -> peak speed {2 * np.pi * args.frequency * np.linalg.norm(a):.2f} m/s")
    t0 = time.monotonic()
    try:
        while rclpy.ok():
            centre = c + a * np.sin(2 * np.pi * args.frequency * (time.monotonic() - t0))
            m = centre - offset                          # marker = centre - offset (yaw 0)
            msg = Msg()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = "fr3_link0"
            if Msg is PointStamped:
                msg.point.x, msg.point.y, msg.point.z = map(float, m)
            else:
                msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, m)
                msg.pose.orientation.w = 1.0
            pub.publish(msg)
            time.sleep(1.0 / args.rate)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
