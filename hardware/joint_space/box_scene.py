#!/usr/bin/env python3
"""
box_scene.py

Look at the cardboard-box scene of pick_place_box.py: NO plan, NO commands, nothing is sent.
Shows, in MuJoCo, where hw_config.py puts the box walls (brown), the padded spheres the
collision model actually sees (yellow, toggle with --no-spheres), the plate (white) and the FR3
(hand mounted like the real robot). Prints every wall's position / extent in the robot base
frame, and live Gamma (+ closest link) of the shown pose.

    python3 hardware/joint_space/box_scene.py                  # robot in the ready pose
    python3 hardware/joint_space/box_scene.py --pose grasp     # a goal from GOALS in pick_place_box.py ("q" goals)
    python3 hardware/joint_space/box_scene.py --q "0 -0.785 0 -2.356 0 1.571 0.785"
    python3 hardware/joint_space/box_scene.py --ros            # mirror the REAL robot live (read only):
                                                               # hand-guide it next to the real box and compare

Viewer keys: E = show frames (base frame: x red, y green, z blue), Tab/Shift+Tab = panels,
double-click + Ctrl-drag = move the camera target.
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "mj_sim"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import hw_config as cfg  # noqa: E402
import pick_place_box as pp  # noqa: E402


def wall_table(walls):
    """Position and axis-aligned extent of every wall in the robot base frame."""
    import mujoco as mj
    print(f"[scene] box: outer footprint {cfg.CBOX_SIZE} m at {np.round(cfg.CBOX_CENTER_XY, 3)}, "
          f"yaw {cfg.CBOX_YAW_DEG} deg   (robot base frame: x forward, y left, z up)")
    print(f"        {'wall':12s} {'centre x, y, z [m]':24s} {'x from..to':16s} {'y from..to':16s} {'z top':6s}")
    for w in walls:
        R = np.zeros(9)
        mj.mju_quat2Mat(R, np.asarray(w.quat, float))
        R = R.reshape(3, 3)
        ext = np.abs(R) @ np.asarray(w.half_size)            # axis-aligned half extent
        c = np.asarray(w.pos, float)
        lo, hi = c - ext, c + ext
        print(f"        {w.name.replace('box_wall_', ''):12s} {str(np.round(c, 3)):24s} "
              f"{lo[0]:+.3f}..{hi[0]:+.3f}   {lo[1]:+.3f}..{hi[1]:+.3f}   {hi[2]:.3f}")
    lx, ly = cfg.CBOX_SIZE[:2]
    for side, ok, want, have in (
            ("front", True, ly, cfg.CBOX_WALLS["front"]["length"]),
            ("back", True, ly, cfg.CBOX_WALLS["back"]["length"]),
            ("left", True, lx - cfg.CBOX_WALLS["front"]["breadth"] - cfg.CBOX_WALLS["back"]["breadth"],
             cfg.CBOX_WALLS["left"]["length"]),
            ("right", True, lx - cfg.CBOX_WALLS["front"]["breadth"] - cfg.CBOX_WALLS["back"]["breadth"],
             cfg.CBOX_WALLS["right"]["length"])):
        if cfg.CBOX_WALLS[side].get("on", True) and abs(want - have) > 1e-3:
            print(f"[scene]   note: {side} length {have:.3f} m, a closed box of CBOX_SIZE needs {want:.3f} m "
                  f"(corners overlap / gap)")
    plate = pp.Plate()
    print(f"[scene] plate: centre {np.round(plate.pos, 3)}, size {cfg.PLATE_SIZE} (x thick, y wide, z tall), "
          f"yaw {cfg.PLATE_YAW_DEG} deg")
    return plate


def main():
    ap = argparse.ArgumentParser(description="Show the pick_place_box scene (box, collision spheres, plate, robot)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--pose", default=None, help="a goal name from GOALS in pick_place_box.py (needs a 'q' goal)")
    src.add_argument("--q", default=None, help="7 joint angles [rad]")
    src.add_argument("--ros", action="store_true", help="mirror the real robot live (read only, publishes nothing)")
    ap.add_argument("--no-spheres", action="store_true", help="hide the collision spheres")
    ap.add_argument("--no-gamma", action="store_true", help="do not compute Gamma (no torch / SDF needed)")
    args = ap.parse_args()

    import mujoco as mj
    import mujoco.viewer
    from fr3_spawn import FR3
    from joint_space_oa_node import spawn_list
    from utils.joint_space_oa import ObstacleSet

    walls = cfg.make_cardboard_box()
    oset = ObstacleSet(walls)
    poses = [(np.asarray(o.pos, float), np.asarray(o.quat, float)) for o in walls]
    centers, radii = oset.world_spheres(poses)
    plate = wall_table(walls)
    print(f"[scene] collision model: {len(centers)} spheres of radius {cfg.CBOX_SPHERE_RADIUS} m "
          f"(yellow), margins {100 * cfg.PP_SAFETY_MARGIN:.1f} cm on every link "
          f"+{100 * cfg.PP_HAND_MARGIN:.1f} cm on the hand")

    robot = FR3(obstacles=spawn_list(walls, oset) + [plate.spawn()])
    m, d = robot.get_model(), robot.get_data()
    fix_deg = pp.fix_hand_mount(m)

    dist = None
    if not args.no_gamma:
        import torch
        torch.set_num_threads(2)
        from utils.joint_space_oa import JSDFCollisionDistance
        margins = {n: cfg.PP_SAFETY_MARGIN + (cfg.PP_HAND_MARGIN if n == "hand" else 0.0)
                   for n in ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand")}
        dist = pp.HandMountedSDF(JSDFCollisionDistance(cfg.CHECKPOINT, device="cpu", link_margins=margins),
                                 np.deg2rad(fix_deg))

    io = None
    if args.ros:
        import signal
        io = pp.make_ros_io(dry_run=True)
        signal.signal(signal.SIGINT, signal.default_int_handler)   # Ctrl+C -> KeyboardInterrupt here, not an
        signal.signal(signal.SIGTERM, signal.default_int_handler)  # rclpy shutdown under the spin thread
        q = None
        print("[scene] mirroring the real robot (read only) ...")
    elif args.q:
        q = np.array([float(v) for v in args.q.replace(",", " ").split()])
    elif args.pose:
        g = pp.GOALS[args.pose]
        if "q" not in g:
            sys.exit(f"[scene] goal '{args.pose}' has no 'q' (xyz/quat goals need the IK: use --q or --ros)")
        q = np.asarray(g["q"], float)
    else:
        q = pp.READY.copy()
    if q is not None and len(q) != 7:
        sys.exit("[scene] --q needs 7 numbers")

    site = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, pp.TCP_SITE)
    try:
        with mujoco.viewer.launch_passive(m, d) as v:
            with v.lock():
                v.cam.lookat[:] = [float(cfg.CBOX_CENTER_XY[0]) * 0.6, float(cfg.CBOX_CENTER_XY[1]) * 0.6, 0.25]
                v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.0, 150, -25
                v.opt.geomgroup[5] = 0 if args.no_spheres else 1
            t_print = 0.0
            while v.is_running():
                if io is not None:
                    qr, age = io.get_q()
                    if qr is not None and age < 0.5:
                        q = np.asarray(qr, float)
                if q is not None:
                    with v.lock():
                        d.qpos[:7] = q
                        mj.mj_forward(m, d)
                    if time.monotonic() - t_print > 0.5:
                        t_print = time.monotonic()
                        tcp = d.site_xpos[site]
                        quat = pp.mat_to_quat_xyzw(d.site_xmat[site].reshape(3, 3))
                        line = f"gripper xyz {np.round(tcp, 3)} quat {np.round(quat, 3)}"
                        if dist is not None:
                            gam, _, info = dist(q, centers, radii)
                            line += f" | Gamma {100 * gam:5.1f} cm ({info['link']})" + \
                                    ("  <-- inside the margin" if gam <= 0.005 else "")
                        print("\r[scene] " + line + "   ", end="", flush=True)
                v.sync()
                time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        if io is not None:
            pp.close_io(io)


if __name__ == "__main__":
    main()
