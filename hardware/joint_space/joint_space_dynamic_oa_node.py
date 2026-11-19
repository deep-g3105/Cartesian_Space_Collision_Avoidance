#!/usr/bin/env python3
"""
joint_space_dynamic_oa_node.py

The task of joint_space_oa_node.py (FR3 cycling between the attractors Q_A and Q_B,
modulated DS + MPPI navigation kernels, IITGN impedance controller), but the obstacle is
an object that MOVES: its pose comes from an ArUco marker topic and the obstacle spheres
are moved to it at every control step. Everything is set in hw_config.py, section
"joint_space_dynamic_oa_node.py" (topic, message type, camera frame, object shape / size,
marker offset, filter, timeout).

Marker source
    --marker ros    subscribe to DYN_MARKER_TOPIC (default with --backend ros)
    --marker sim    no camera: the object moves sinusoidally (default with --backend mujoco)

Run (system python, ROS 2 sourced for the ros backend / ros marker):
    python3 hardware/joint_space/joint_space_dynamic_oa_node.py --backend mujoco --viz          # all simulated
    python3 hardware/joint_space/fake_aruco_marker.py &                                          # fake marker topic
    python3 hardware/joint_space/joint_space_dynamic_oa_node.py --backend mujoco --marker ros --viz
    python3 hardware/joint_space/joint_space_dynamic_oa_node.py --dry-run --viz                  # real robot, no commands
    python3 hardware/joint_space/joint_space_dynamic_oa_node.py --viz                            # real robot

Safety: as joint_space_oa_node.py (Ctrl+C, stale joint states, tracking error, Gamma of the
measured robot < MIN_MEASURED_GAMMA -> stop, the controller holds the position), plus: no
marker message for DYN_MARKER_TIMEOUT -> stop. The avoidance is reactive (it uses where the
object IS, not where it is going): move the object at hand speed, not at the robot.
"""

import argparse
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "mj_sim"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import hw_config as cfg  # noqa: E402
from joint_space_oa_core import JointSpaceOARunner  # noqa: E402
from joint_space_oa_node import MujocoIO, RosIO, Viewer  # noqa: E402

OBJ = "marker_object"


def yaw_quat(yaw):
    """(w, x, y, z) of a rotation about z."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_xyzw_to_mat(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------------- #
# where the object is
# ---------------------------------------------------------------------- #
class MarkerTracker:
    """Latest object pose (centre, yaw) in the robot base frame, from the ArUco marker topic.
    get() -> (pos (3,), quat (w, x, y, z), age [s]); age = inf before the first message."""

    def __init__(self, node=None):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        self.rclpy = rclpy
        self._own = node is None                       # own node + executor (e.g. --backend mujoco --marker ros)
        if self._own:
            self._init_here = not rclpy.ok()
            if self._init_here:
                rclpy.init()
            from rclpy.executors import SingleThreadedExecutor
            node = rclpy.create_node("dynamic_oa_marker")
            self.executor = SingleThreadedExecutor()
            self.executor.add_node(node)
            self._spin = threading.Thread(target=self.executor.spin, daemon=True)
        self.node = node
        if cfg.DYN_MARKER_MSG == "point":
            from geometry_msgs.msg import PointStamped as Msg
        elif cfg.DYN_MARKER_MSG == "pose":
            from geometry_msgs.msg import PoseStamped as Msg
        else:
            raise ValueError(f"DYN_MARKER_MSG must be 'point' or 'pose', not {cfg.DYN_MARKER_MSG!r}")
        self.T = np.asarray(cfg.DYN_T_BASE_CAMERA, float)
        self.offset = np.asarray(cfg.DYN_MARKER_OFFSET, float)
        self._lock = threading.Lock()
        self._pos, self._yaw, self._stamp = None, 0.0, -np.inf
        self.received, self.rejected = 0, 0
        node.create_subscription(Msg, cfg.DYN_MARKER_TOPIC, self._on_msg, qos_profile_sensor_data)
        if self._own:
            self._spin.start()

    def _on_msg(self, msg):
        if cfg.DYN_MARKER_MSG == "point":
            p, R_m = msg.point, None
        else:
            p, o = msg.pose.position, msg.pose.orientation
            R_m = quat_xyzw_to_mat(o.x, o.y, o.z, o.w)
        pm = np.array([p.x, p.y, p.z], float)
        if not cfg.DYN_MARKER_IN_BASE_FRAME:          # camera frame -> base frame
            pm = self.T[:3, :3] @ pm + self.T[:3, 3]
            if R_m is not None:
                R_m = self.T[:3, :3] @ R_m
        yaw = 0.0
        if cfg.DYN_USE_MARKER_YAW and R_m is not None:
            yaw = float(np.arctan2(R_m[1, 0], R_m[0, 0]))    # marker x axis projected on the table
        centre = pm + rot_z(yaw) @ self.offset
        if not np.all(np.isfinite(centre)):
            return
        with self._lock:
            if self._pos is not None and np.linalg.norm(centre - self._pos) > cfg.DYN_MAX_JUMP:
                self.rejected += 1
                return
            a = cfg.DYN_FILTER if self._pos is not None else 1.0
            self._pos = centre if self._pos is None else a * centre + (1 - a) * self._pos
            dyaw = np.arctan2(np.sin(yaw - self._yaw), np.cos(yaw - self._yaw))
            self._yaw = self._yaw + a * dyaw
            self._stamp = time.monotonic()
            self.received += 1

    def get(self):
        with self._lock:
            if self._pos is None:
                return None, None, np.inf
            return self._pos.copy(), yaw_quat(self._yaw), time.monotonic() - self._stamp

    def close(self):
        if self._own:
            self.executor.shutdown()
            self._spin.join(timeout=2.0)
            self.node.destroy_node()
            if self._init_here and self.rclpy.ok():
                self.rclpy.shutdown()


class SimTracker:
    """--marker sim: the object moves sinusoidally around DYN_INITIAL_POS."""

    def __init__(self):
        self.c = np.asarray(cfg.DYN_INITIAL_POS, float)
        self.a = np.asarray(cfg.DYN_SIM_AMPLITUDE, float)
        self.t0 = time.monotonic()
        self.received, self.rejected = 0, 0

    def get(self):
        t = time.monotonic() - self.t0
        return self.c + self.a * np.sin(2 * np.pi * cfg.DYN_SIM_FREQUENCY * t), yaw_quat(0.0), 0.0

    def close(self):
        pass


# ---------------------------------------------------------------------- #
# moving the obstacle (Gamma / MPC spheres and the MuJoCo body)
# ---------------------------------------------------------------------- #
class DynamicObstacle:
    """Moves the object's spheres in the runner (control loop and MPC read runner.centers)
    and drops the MPC kernels once the object moved DYN_KERNEL_RESET since they were made."""

    def __init__(self, runner):
        self.runner = runner
        self.k = [o.name for o in runner.obstacles].index(OBJ)
        self.poses = [(np.asarray(o.pos, float), np.asarray(o.quat, float)) for o in runner.obstacles]
        self.pos_at_kernels = self.poses[self.k][0].copy()
        self.resets = 0
        self.vel = np.zeros(3)                         # estimated object velocity [m/s]
        self._last_pos, self._last_t = None, None
        self.max_evade = 0.0

    def _update_velocity(self, pos):
        t = time.monotonic()
        if self._last_pos is None:
            self._last_pos, self._last_t = pos.copy(), t
            return
        dt = t - self._last_t
        if np.linalg.norm(pos - self._last_pos) > 1e-6 and dt > 1e-3:    # a new marker position
            v = (pos - self._last_pos) / dt
            a = cfg.DYN_VEL_FILTER
            self.vel = a * v + (1 - a) * self.vel
            self._last_pos, self._last_t = pos.copy(), t
        elif dt > 0.3:                                 # no change for a while: standing still
            self.vel = np.zeros(3)

    def evade(self, q_ref, qdot_ref, dt):
        """Give way to an approaching object: if the object's motion makes Gamma(q_ref) shrink
        (dGamma/dt < 0) and Gamma < DYN_EVADE_DIST, add a joint velocity along grad Gamma that
        cancels that rate (x DYN_EVADE_GAIN). Returns the corrected (q_ref, qdot_ref)."""
        r = self.runner
        if not cfg.DYN_EVADE or np.linalg.norm(self.vel) < 1e-3:
            return q_ref, qdot_ref
        h = 0.05                                       # s, Gamma with the object where it will be in h
        pos, quat = self.poses[self.k]
        ahead = list(self.poses)
        ahead[self.k] = (pos + self.vel * h, quat)
        c_ahead, _ = r.obstacle_set.world_spheres(ahead)
        g_now, grad, _ = r.dist_ctrl(q_ref, r.centers, r.radii)
        g_ahead = r.dist_ctrl(q_ref, c_ahead, r.radii)[0]
        dgdt = (g_ahead - g_now) / h                   # rate of change of Gamma caused by the object alone
        gn2 = float(grad @ grad)
        if dgdt >= 0.0 or g_now >= cfg.DYN_EVADE_DIST or gn2 < 1e-9:
            return q_ref, qdot_ref
        w = float(np.clip(1.0 - g_now / cfg.DYN_EVADE_DIST, 0.0, 1.0))
        qd_e = (-dgdt * cfg.DYN_EVADE_GAIN * w / gn2) * grad
        qd_e /= max(1.0, float(np.max(np.abs(qd_e) / cfg.MAX_QDOT)))       # FR3 speed cap of the reference
        self.max_evade = max(self.max_evade, float(np.linalg.norm(qd_e)))
        q_new = np.clip(q_ref + qd_e * dt, cfg.Q_MIN + 0.05, cfg.Q_MAX - 0.05)
        with r.lock:
            r.q_ref = q_new
        return q_new, qdot_ref + qd_e

    def set(self, pos, quat):
        self._update_velocity(pos)
        self.poses[self.k] = (pos, quat)
        centers, _ = self.runner.obstacle_set.world_spheres(self.poses)
        self.runner.centers = centers                  # one assignment: the threads see old or new, never mixed
        if np.linalg.norm(pos - self.pos_at_kernels) > cfg.DYN_KERNEL_RESET:
            self.pos_at_kernels = pos.copy()
            r = self.runner
            if r.use_mpc and (len(r.policy) > 0 or r.planner.num_kernels > 0):
                with r.lock:
                    r.goal_epoch += 1                  # the MPC thread resets its planner on a new epoch
                    r.policy.clear()
                self.resets += 1


def set_mocap(model, data, name, pos, quat):
    import mujoco as mj
    mid = model.body_mocapid[mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)]
    data.mocap_pos[mid] = pos
    data.mocap_quat[mid] = quat


class DynViewer(Viewer):
    """The node's viewer; the object is drawn where the tracker says it is."""

    def __init__(self, obstacles, runner, io, tracker, show_spheres=False):
        super().__init__(obstacles, runner, io, show_spheres)
        self.tracker = tracker

    def update(self):
        if self.mirror:                                # ros backend: mirror model (sim: moved by the control loop)
            pos, quat, _ = self.tracker.get()
            if pos is not None:
                set_mocap(self.model, self.data, OBJ, pos, quat)
        super().update()


def close_ros_io(io):
    """RosIO.close(), but let the spin thread finish first (else rclpy aborts at exit)."""
    io.executor.shutdown()
    io._spin.join(timeout=2.0)
    io.node.destroy_node()
    if io.rclpy.ok():
        io.rclpy.shutdown()


# ---------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="FR3 joint-space obstacle avoidance of a marker-tracked moving object")
    ap.add_argument("--backend", choices=["ros", "mujoco"], default="ros")
    ap.add_argument("--marker", choices=["ros", "sim"], default=None,
                    help="object pose from DYN_MARKER_TOPIC (ros) or a simulated motion (sim). "
                         "Default: ros with --backend ros, sim with --backend mujoco")
    ap.add_argument("--dry-run", action="store_true", help="ros backend: do not publish any command")
    ap.add_argument("--viz", action="store_true", help="MuJoCo viewer: robot, moving object, predicted path, kernels")
    ap.add_argument("--show-spheres", action="store_true", help="--viz: show the sphere model of the obstacles")
    ap.add_argument("--no-mpc", action="store_true", help="plain modulation, no navigation kernels")
    ap.add_argument("--speed", type=float, default=None, help=f"DS speed [rad/s] (default {cfg.DS_SPEED})")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0: Ctrl+C)")
    ap.add_argument("--mpc-device", default="cuda")
    ap.add_argument("--ctrl-device", default="cpu", help="device of the control loop's Gamma (cpu / cuda)")
    args = ap.parse_args()
    marker_src = args.marker or ("ros" if args.backend == "ros" else "sim")

    import torch
    if not torch.cuda.is_available():
        if args.mpc_device == "cuda":
            print("[dyn] WARNING: CUDA not available, MPC on CPU (slow)")
            args.mpc_device = "cpu"
        args.ctrl_device = "cpu"
    torch.set_num_threads(2)

    # runner config: hw_config, with the marker object (+ the static obstacles if DYN_KEEP_STATIC)
    tcfg = SimpleNamespace(**{k: v for k, v in vars(cfg).items() if not k.startswith("__")})
    tcfg.make_obstacles = lambda: (cfg.make_obstacles() if cfg.DYN_KEEP_STATIC else []) + [cfg.make_dynamic_object()]
    runner = JointSpaceOARunner(tcfg, use_mpc=not args.no_mpc, mpc_device=args.mpc_device,
                                ctrl_device=args.ctrl_device, speed=args.speed)
    dyn = DynamicObstacle(runner)
    print(f"[dyn] object {cfg.DYN_OBJECT} {cfg.DYN_OBJECT_SIZE} m ({len(runner.obstacle_set._local[dyn.k][0])} spheres)"
          f"{' + static obstacles' if cfg.DYN_KEEP_STATIC else ''} | marker {marker_src}"
          f"{' ' + cfg.DYN_MARKER_TOPIC + ' (' + cfg.DYN_MARKER_MSG + ')' if marker_src == 'ros' else ''}"
          f" | Q_A {cfg.Q_A} | Q_B {cfg.Q_B} | speed {runner.speed} rad/s | control {cfg.CONTROL_RATE:.0f} Hz"
          f" | MPC {'OFF' if args.no_mpc else 'ON (' + args.mpc_device + ')'} | backend {args.backend}"
          f"{' DRY RUN' if args.dry_run else ''}")

    io = RosIO(args.dry_run) if args.backend == "ros" else MujocoIO(runner.obstacles, runner.obstacle_set)
    tracker = (MarkerTracker(io.node if isinstance(io, RosIO) else None) if marker_src == "ros" else SimTracker())

    def shutdown():
        tracker.close()
        if isinstance(io, RosIO):
            close_ros_io(io)
        else:
            io.close()

    # wait for the first joint state and the first marker
    t_wait = time.monotonic()
    while True:
        q, age = io.get_q()
        pos, quat, m_age = tracker.get()
        if q is not None and age < cfg.MAX_STATE_AGE and pos is not None:
            break
        if time.monotonic() - t_wait > 10.0:
            print(f"[dyn] after 10 s: " + ("no joint states on " + cfg.JOINT_STATE_TOPIC if q is None or age >= cfg.MAX_STATE_AGE
                                          else f"no marker on {cfg.DYN_MARKER_TOPIC} ({cfg.DYN_MARKER_MSG})")
                  + " - not starting")
            shutdown()
            return
        time.sleep(0.01)
    dyn.set(pos, quat)
    if isinstance(io, MujocoIO):
        with io.lock:
            set_mocap(io.model, io.data, OBJ, pos, quat)

    gamma0 = runner.measured_gamma(q)
    print(f"[dyn] start q = {np.round(q, 3)} | object at {np.round(pos, 3)} | Gamma(q) = {100 * gamma0:.1f} cm")
    if gamma0 < 0.0:
        print("[dyn] the robot is already inside the object's margin - move the object away first")
        shutdown()
        return

    viewer = DynViewer(runner.obstacles, runner, io, tracker, args.show_spheres) if args.viz else None
    runner.start(q)
    state = {"reason": None}
    stop_flag = threading.Event()
    stats = {"overruns": 0, "steps": 0, "max_err": 0.0, "min_gamma_meas": np.inf, "contacts": 0,
             "max_marker_age": 0.0}

    def control_loop():
        dt = runner.dt
        t_next = t_start = time.perf_counter()
        last_print = 0.0
        try:
            while not stop_flag.is_set():
                q, age = io.get_q()
                if age > cfg.MAX_STATE_AGE:
                    state["reason"] = f"joint states are {1e3 * age:.0f} ms old"
                    break
                pos, quat, m_age = tracker.get()
                stats["max_marker_age"] = max(stats["max_marker_age"], m_age)
                if cfg.DYN_MARKER_TIMEOUT > 0 and m_age > cfg.DYN_MARKER_TIMEOUT:
                    state["reason"] = f"no marker for {m_age:.2f} s (DYN_MARKER_TIMEOUT {cfg.DYN_MARKER_TIMEOUT} s)"
                    break
                dyn.set(pos, quat)
                if isinstance(io, MujocoIO):
                    with io.lock:
                        set_mocap(io.model, io.data, OBJ, pos, quat)

                q_ref, qdot_ref = runner.step(None if args.dry_run else q)
                q_ref, qdot_ref = dyn.evade(q_ref, qdot_ref, dt)
                io.send(q_ref, qdot_ref)
                err = float(np.linalg.norm(q_ref - q))
                stats["max_err"] = max(stats["max_err"], err)
                if err > cfg.MAX_TRACK_ERROR and not args.dry_run:
                    state["reason"] = f"tracking error {err:.3f} rad > {cfg.MAX_TRACK_ERROR}"
                    break
                if stats["steps"] % 5 == 0:          # the object moves: check the measured robot more often
                    gm = runner.measured_gamma(q)
                    stats["min_gamma_meas"] = min(stats["min_gamma_meas"], gm)
                    if gm < cfg.MIN_MEASURED_GAMMA and not args.dry_run:
                        state["reason"] = f"Gamma(measured q) = {100 * gm:.1f} cm (object too close)"
                        break
                if isinstance(io, MujocoIO) and io.contacts():
                    stats["contacts"] += 1
                stats["steps"] += 1

                t = time.perf_counter()
                if t - last_print > 1.0:
                    last_print = t
                    print(f"[dyn] t {t - t_start:6.1f}s | object {np.round(pos, 3)} | {runner.status()}"
                          f" | track err {err:.3f} rad")
                if args.duration > 0 and t - t_start > args.duration:
                    state["reason"] = "duration reached"
                    break
                t_next += dt
                if t_next < time.perf_counter():
                    stats["overruns"] += 1
                    t_next = time.perf_counter()
                time.sleep(max(0.0, t_next - time.perf_counter()))
        except Exception as e:   # noqa: BLE001 - anything -> hold the robot
            state["reason"] = f"exception in control loop: {e!r}"
        finally:
            io.hold()
            stop_flag.set()

    ctrl = threading.Thread(target=control_loop, daemon=True)
    ctrl.start()
    try:
        while not stop_flag.is_set():
            if viewer is not None:
                if not viewer.running():
                    state["reason"] = "viewer closed"
                    break
                viewer.update()
            time.sleep(1 / 20)
    except KeyboardInterrupt:
        state["reason"] = "Ctrl+C"
    stop_flag.set()
    ctrl.join(timeout=2.0)
    runner.stop()
    io.hold()
    print(f"\n[dyn] stopped: {state['reason']} -> controller holds the current position")
    print(f"[dyn] {runner.summary()} | control steps {stats['steps']} ({stats['overruns']} overruns) | "
          f"max track err {stats['max_err']:.3f} rad | min Gamma(measured) {100 * stats['min_gamma_meas']:.1f} cm"
          f" | marker msgs {tracker.received} (rejected jumps {tracker.rejected}), oldest {stats['max_marker_age']:.2f} s"
          f" | kernel resets (object moved) {dyn.resets} | max evasion {dyn.max_evade:.2f} rad/s"
          + (f" | sim contact steps {stats['contacts']}" if isinstance(io, MujocoIO) else ""))
    shutdown()
    if viewer is not None:
        viewer.close()
        time.sleep(0.2)


if __name__ == "__main__":
    main()
