"""
pick_place_box.py

Pick a plate from inside an open cardboard box and place it outside the box with
the FR3, using the joint-space obstacle avoidance (modulated DS + MPPI kernels,
Koptev et al. IJRR 2024) to keep the arm off the four box walls.

    - GOALS (gripper positions) are right below, at the top of this file.
    - The TASK (sequence of moves and gripper actions) is in main(), in one place.
    - The box, the plate, margins, speed, gripper force: hw_config.py, section
      "pick_place_box.py" at the end of the file.

Run (system python, see README.md; the bringup of Terminal 1 for --backend ros):
    python3 hardware/joint_space/pick_place_box.py --backend mujoco --viz          # simulation first
    python3 hardware/joint_space/pick_place_box.py --dry-run --viz                 # robot: compute, send nothing
    python3 hardware/joint_space/pick_place_box.py --viz                           # robot
Options: --no-mpc, --show-spheres, --speed, --no-gripper (robot: skip the gripper actions).

Moves
    goto   the modulated DS (+ MPC) brings the arm to the goal along its own path,
           avoiding the walls (free motion, e.g. to above the box).
    line   the gripper goes along a straight line from the previous goal to this one
           (a chain of close attractors), still modulated, i.e. the walls are still
           avoided: going into / out of the box and carrying the plate.
Gripper orientation: the quaternion of each goal is the Franka end-effector frame
(O_T_EE, frame fr3_hand_tcp): z = approach (out of the fingers), y = direction the
fingers close along, origin between the fingertip pads. It is what the robot publishes on
    ros2 topic echo --once /NS_1/franka_robot_state_broadcaster/current_pose
(pose.position = xyz, pose.orientation = x, y, z, w), so a pose taught by hand guiding can
be copied in directly. Ready pose: xyz (0.307, 0, 0.487), quat [1, 0, 0, 0].
Note: mj_sim/robot_files/franka_fr3/fr3.xml has the fr3_link7 frame rotated by 90 deg
about its axis w.r.t. the real FR3, so the Franka Hand sits rotated by 90 deg there; this
script corrects the hand mount in its own MuJoCo models (fix_hand_mount), so IK, sim and
viewer match the real robot. The learned SDF (Gamma) was trained on the uncorrected model.

The plate in the gripper is NOT in the collision model (only the arm and the hand
are): carry it with "line" moves and lift it high enough to clear the walls
(lift height >= wall height + how far the plate hangs below the fingers + margin).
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
for p in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "mj_sim"), HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import hw_config as cfg  # noqa: E402
# from mj_sim import fr3_spawn

# ====================================================================== #
# GOALS (robot base frame, metres)
#   "xyz":  position of the gripper centre (between the fingertip pads)
#   "quat": orientation of the gripper as a quaternion [x, y, z, w] (ROS order), Franka
#           end-effector frame: z = approach direction, y = direction the fingers close along.
#           (normalised automatically; read both from .../franka_robot_state_broadcaster/current_pose)
#   or "q": a joint configuration (7 values, rad) instead of xyz / quat.
# Defaults match the default box / plate of hw_config.py: box centre (0.55, -0.10), all walls
# 0.15 m high, plate 0.12 m high standing at the box centre, gripped 2.5 cm below its top.
# DOWN_X: gripper pointing down, fingers closing along the base x axis (across the plate's
# thickness for PLATE_YAW_DEG = 0). The ready pose [1, 0, 0, 0] closes along the base y axis.
# ====================================================================== #
DOWN_X = [0.7071068, 0.7071068, 0.0, 0.0]     # [x, y, z, w]
GOALS = {
    "home":      {"q": [-0.0002, -0.7840, 0.0014, -2.3547, -0.0113, 1.5751, 0.7688]},
    # "pre_grasp": {"xyz": [0.55, -0.10, 0.33], "quat": DOWN_X},    # above the plate
    "grasp":     {"q": [-0.0399, -0.0356, 0.0046, -1.9637, -0.0647, 1.9061, 0.7439]},   # fingers around the plate, inside the box
    # "lift":      {"xyz": [0.55, -0.10, 0.33], "quat": DOWN_X},    # plate bottom 0.235 m > walls 0.15 m
    "pre_place": {"q": [0.8410, -0.8704, -1.7334, -2.1851, -0.0326, 3.3082, 1.0717]},     # outside, beyond the left (+y) wall
    "place":     {"q": [1.1691, -1.4212, -1.9982, -2.0423, -0.0340, 2.9926, 0.8304]},     # plate standing on the table
    "retreat":   {"q": [1.0018, -1.4249, -1.9697, -2.0776, -0.0348, 3.1132, 0.7717]},
}

READY = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
TCP_SITE = "fr3_hand_gripper_center_site"


READY_EE_R = np.diag([1.0, -1.0, -1.0])        # real FR3 O_T_EE rotation at the exact ready pose (Franka docs)
READY_EXACT = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])


def quat_xyzw_to_mat(qxyzw):
    x, y, z, w = np.asarray(qxyzw, float) / np.linalg.norm(qxyzw)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat_xyzw(R):
    import mujoco as mj
    q = np.zeros(4)
    mj.mju_mat2Quat(q, np.asarray(R, float).flatten())      # w, x, y, z
    q = np.array([q[1], q[2], q[3], q[0]])
    k = int(np.argmax(np.abs(q) > 1e-9)) if q[3] < 1e-9 else 3      # same sign convention: w > 0,
    return q if q[k] > 0 else -q                                     # else first non-zero > 0


def slerp_mat(R0, R1, s):
    """Rotation s in [0, 1] of the way from R0 to R1 (about the fixed relative axis)."""
    M = R0.T @ R1
    ang = np.arccos(np.clip((np.trace(M) - 1) / 2, -1.0, 1.0))
    if ang < 1e-9:
        return R0.copy()
    if ang > np.pi - 1e-6:                  # 180 deg: axis from the symmetric part
        w, v = np.linalg.eigh((M + M.T) / 2)
        axis = v[:, np.argmax(w)]
    else:
        axis = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / (2 * np.sin(ang))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = s * ang
    return R0 @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K)


def fix_hand_mount(model):
    """Rotate the Franka Hand about the flange axis so the gripper centre site has the real
    FR3 end-effector orientation (READY_EE_R at READY). fr3.xml's fr3_link7 frame is turned
    by 90 deg about z w.r.t. the Franka kinematics, which turns the attached hand as well.
    Returns the correction [deg] (0 if the model is already right)."""
    import mujoco as mj
    d = mj.MjData(model)
    d.qpos[:7] = READY_EXACT
    mj.mj_kinematics(model, d)
    site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, TCP_SITE)
    M = d.site_xmat[site].reshape(3, 3).T @ READY_EE_R
    theta = float(np.arctan2(M[1, 0], M[0, 0]))       # a rotation about the approach axis only
    if abs(theta) > 1e-6:
        hand = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "fr3_hand_hand")
        rz = np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)])
        out = np.zeros(4)
        mj.mju_mulQuat(out, rz, model.body_quat[hand].copy())
        model.body_quat[hand] = out
        mj.mj_kinematics(model, d)
        assert np.allclose(d.site_xmat[site].reshape(3, 3), READY_EE_R, atol=1e-6), "hand mount fix failed"
    return float(np.rad2deg(theta))


# ---------------------------------------------------------------------- #
# inverse kinematics of the gripper centre (MuJoCo FR3 model, hand mount corrected)
# ---------------------------------------------------------------------- #
class GripperIK:
    def __init__(self):
        import mujoco as mj
        from fr3_spawn import FR3
        self.mj = mj
        self.model = FR3().get_model()
        self.mount_fix_deg = fix_hand_mount(self.model)
        self.data = mj.MjData(self.model)
        self.site = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, TCP_SITE)
        self.lo, self.hi = cfg.Q_MIN + 0.05, cfg.Q_MAX - 0.05

    def fk(self, q):
        self.data.qpos[:7] = q
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)      # needed by mj_jacSite
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, xyz, R_target, seed, iters=400):
        """Gripper centre at xyz with orientation R_target (Franka EE frame). Damped least
        squares, pulled towards the seed in the null space."""
        mj = self.mj
        xt, Rt = np.asarray(xyz, float), np.asarray(R_target, float)
        q = np.clip(np.asarray(seed, float).copy(), self.lo, self.hi)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iters):
            x, R = self.fk(q)
            e = np.concatenate([xt - x, 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))])
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
                return q, True
            mj.mj_jacSite(self.model, self.data, jp, jr, self.site)
            J = np.vstack([jp[:, :7], jr[:, :7]])
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.1 * (seed - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        x, R = self.fk(q)
        rot_err = np.arccos(np.clip((np.trace(R.T @ Rt) - 1) / 2, -1, 1))
        return q, bool(np.linalg.norm(xt - x) < 2e-3 and rot_err < np.deg2rad(1.0))


# ---------------------------------------------------------------------- #
# nominal DS with goals set by the task (replaces the runner's Q_A <-> Q_B cycle)
# ---------------------------------------------------------------------- #
class TaskDS:
    """Same interface as CyclicJointDS for JointSpaceOARunner; the goal is set from outside.
    index changes on every new MOVE (the runner then clears the navigation kernels),
    not on the intermediate points of a line move."""

    def __init__(self, q_goal, speed, slow_radius=0.15):
        from utils.joint_space_oa import LinearJointDS
        self._Linear = LinearJointDS
        self.speed, self.slow_radius = speed, slow_radius
        self.index, self.reached = 0, 0
        self._ds = LinearJointDS(np.asarray(q_goal, float), speed, slow_radius)

    def set_goal(self, q_goal, new_move=True, slow_radius=None):
        self._ds = self._Linear(np.asarray(q_goal, float), self.speed, slow_radius or self.slow_radius)
        if new_move:
            self.index += 1

    @property
    def q_goal(self):
        return self._ds.q_goal

    def __call__(self, q):
        return self._ds(q)

    def batch(self, Q):
        return self._ds.batch(Q)

    def distance(self, q):
        return self._ds.distance(q)


# ---------------------------------------------------------------------- #
# the plate (drawn in MuJoCo; follows the gripper while grasped)
# ---------------------------------------------------------------------- #
def quat_from_mat(R):
    import mujoco as mj
    q = np.zeros(4)
    mj.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


class Plate:
    def __init__(self):
        yaw = np.deg2rad(cfg.PLATE_YAW_DEG)
        self.size = np.asarray(cfg.PLATE_SIZE, float)
        self.pos = np.array([cfg.PLATE_CENTER_XY[0], cfg.PLATE_CENTER_XY[1], self.size[2] / 2])
        self.R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        self.attached = False
        self._rel_p, self._rel_R = None, None
        from utils.joint_space_oa import BoxObstacle
        self._surf = BoxObstacle("p", [0, 0, 0], self.size / 2).surface_points(0.01)
        self.walls = cfg.make_cardboard_box()
        self._walls = [(np.asarray(w.pos), self._quat_mat(w.quat), np.asarray(w.half_size)) for w in self.walls]

    @staticmethod
    def _quat_mat(q):
        import mujoco as mj
        R = np.zeros(9)
        mj.mju_quat2Mat(R, np.asarray(q, float))
        return R.reshape(3, 3)

    def spawn(self):
        return {"name": "plate", "pos": self.pos.copy(), "quat": quat_from_mat(self.R),
                "geoms": [{"type": "box", "size": list(self.size / 2), "rgba": (0.92, 0.92, 0.88, 1.0),
                           "contype": 0, "conaffinity": 0}]}

    def between_fingers(self, tcp, R_tcp):
        """Is the plate between the open fingers (TCP inside the plate's grasp region, fingers across
        its thickness)?"""
        p = self.R.T @ (tcp - self.pos)
        top = self.size[2] / 2
        across = abs(float((self.R[:, 0]) @ R_tcp[:, 1])) > np.cos(np.deg2rad(25))   # fingers move along site y
        return (abs(p[0]) < self.size[0] / 2 + 0.01 and abs(p[1]) < self.size[1] / 2
                and top - 0.07 < p[2] < top + 0.005 and across)

    def attach(self, tcp, R_tcp):
        self._rel_R = R_tcp.T @ self.R
        self._rel_p = R_tcp.T @ (self.pos - tcp)
        self.attached = True

    def release(self):
        """Let go: the plate drops (upright) onto the table where it is."""
        self.attached = False
        self.pos[2] = self.size[2] / 2
        z = self.R[:, 0].copy()
        yaw = np.arctan2(z[1], z[0])
        self.R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])

    def follow(self, tcp, R_tcp):
        if self.attached:
            self.R = R_tcp @ self._rel_R
            self.pos = tcp + R_tcp @ self._rel_p

    def write(self, model, data, mocap_id):
        data.mocap_pos[mocap_id] = self.pos
        data.mocap_quat[mocap_id] = quat_from_mat(self.R)

    def wall_clearance(self):
        """Smallest distance [m] between the plate and the box walls (< 0: overlap)."""
        pts = self.pos + self._surf @ self.R.T
        best = np.inf
        for c, R, h in self._walls:
            loc = np.abs((pts - c) @ R) - h
            out = np.linalg.norm(np.maximum(loc, 0.0), axis=1)
            inside = np.minimum(loc.max(axis=1), 0.0)
            best = min(best, float((out + inside).min()))
        return best


# ---------------------------------------------------------------------- #
# MuJoCo backend with the plate and a controllable gripper
# ---------------------------------------------------------------------- #
def make_sim_io(obstacles, obstacle_set, plate):
    from joint_space_oa_node import MujocoIO, spawn_list

    class PickPlaceSim(MujocoIO):
        def __init__(self):
            import mujoco as mj
            from fr3_spawn import FR3, FrankaGripper
            self.mj = mj
            robot = FR3(obstacles=spawn_list(obstacles, obstacle_set) + [plate.spawn()])
            self.model, self.data = robot.get_model(), robot.get_data()
            fix_hand_mount(self.model)
            self.model.opt.timestep = 0.001
            self.gripper = FrankaGripper(self.model, self.data)
            self.grip_ctrl = FrankaGripper.OPEN_CTRL
            self.data.qpos[:7] = READY
            mj.mj_forward(self.model, self.data)
            self.site = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, TCP_SITE)
            self.plate_mocap = self.model.body_mocapid[mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "plate")]
            self.q_d, self.dq_d = READY.copy(), np.zeros(7)
            self.obs_bodies = {mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, o.name) for o in obstacles}
            self.lock = threading.Lock()
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

        def _loop(self):
            dt = self.model.opt.timestep
            while self._running:
                t0 = time.perf_counter()
                with self.lock:
                    q, dq = self.data.qpos[:7], self.data.qvel[:7]
                    tau = cfg.K_GAINS * (self.q_d - q) + cfg.D_GAINS * (self.dq_d - dq) + self.data.qfrc_bias[:7]
                    self.data.ctrl[:7] = np.clip(tau, -cfg.TORQUE_LIMITS, cfg.TORQUE_LIMITS)
                    self.gripper.set(self.grip_ctrl)
                    self.mj.mj_step(self.model, self.data)
                    plate.follow(*self.tcp())
                    plate.write(self.model, self.data, self.plate_mocap)
                time.sleep(max(0.0, dt - (time.perf_counter() - t0)))

        def tcp(self):
            return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

        def finger_width(self):
            with self.lock:
                return float(self.data.qpos[7] + self.data.qpos[8])

        def gripper_to(self, width, timeout=2.0):
            with self.lock:
                self.grip_ctrl = float(np.clip(width / cfg.GRIPPER_OPEN_WIDTH, 0, 1)) * 255.0
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout and abs(self.finger_width() - width) > 0.002:
                time.sleep(0.02)

    return PickPlaceSim()


# ---------------------------------------------------------------------- #
# ROS backend with a light joint-state subscription
# ---------------------------------------------------------------------- #
def make_ros_io(dry_run):
    """The node's RosIO (same topics / commands / stop), but the 1 kHz joint states are kept
    as raw bytes and decoded only when read (~150 Hz). Decoding every message in Python held
    the GIL so often that the control loop (whose Gamma re-takes the GIL after every torch op)
    dropped to a few Hz for seconds at a time."""
    from joint_space_oa_node import RosIO

    class LightRosIO(RosIO):
        def __init__(self, dry_run):
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
            from rclpy.serialization import deserialize_message
            from sensor_msgs.msg import JointState
            from std_msgs.msg import String
            self.rclpy, self.JointState, self.String = rclpy, JointState, String
            self._deserialize = deserialize_message
            self.dry_run = dry_run
            rclpy.init()
            self.node = rclpy.create_node("pick_place_box")
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
            self.node.create_subscription(JointState, cfg.JOINT_STATE_TOPIC, self._on_raw, qos, raw=True)
            self.cmd_pub = self.node.create_publisher(JointState, cfg.COMMAND_TOPIC, qos)
            self.cfg_pub = self.node.create_publisher(String, cfg.CONFIG_TOPIC, 10)
            self._raw, self._stamp = None, 0.0
            self._cache = (None, None)               # (raw bytes, decoded q)
            self._lock = threading.Lock()
            self.executor = SingleThreadedExecutor()
            self.executor.add_node(self.node)
            self._spin = threading.Thread(target=self.executor.spin, daemon=True)
            self._spin.start()

        def _on_raw(self, raw):
            with self._lock:
                self._raw, self._stamp = raw, time.monotonic()

        def get_q(self):
            with self._lock:
                raw, stamp, (c_raw, c_q) = self._raw, self._stamp, self._cache
            if raw is None:
                return None, np.inf
            if raw is not c_raw:
                msg = self._deserialize(raw, self.JointState)
                idx = {n: i for i, n in enumerate(msg.name)}
                if not all(n in idx for n in cfg.JOINT_NAMES):
                    return None, np.inf
                c_q = np.array([msg.position[idx[n]] for n in cfg.JOINT_NAMES])
                with self._lock:
                    self._cache = (raw, c_q)
            return c_q.copy(), time.monotonic() - stamp

    return LightRosIO(dry_run)


# ---------------------------------------------------------------------- #
# gripper actions on both backends
# ---------------------------------------------------------------------- #
class Gripper:
    def __init__(self, io, plate, ik, backend, enabled):
        self.io, self.plate, self.ik, self.backend, self.enabled = io, plate, ik, backend, enabled
        self.client = None
        if backend == "ros" and enabled:
            from gripper import GripperClient
            self.client = GripperClient()

    def _tcp(self):
        if self.backend == "mujoco":
            with self.io.lock:
                return self.io.tcp()
        q, _ = self.io.get_q()
        return self.ik.fk(q)

    def __call__(self, action, **kw) -> bool:
        # "grasp" and "close" are the same: close with GRIPPER_FORCE, no expected-width check
        # (succeeds whatever the fingers end up on)
        width = kw.get("width", cfg.GRIPPER_OPEN_WIDTH)
        force = kw.get("force", cfg.GRIPPER_FORCE)
        if self.backend == "mujoco":
            if action == "open":
                if self.plate.attached:
                    with self.io.lock:
                        self.plate.release()
                self.io.gripper_to(width)
                return True
            holding = self.plate.between_fingers(*self._tcp())
            self.io.gripper_to(cfg.PLATE_SIZE[0] if holding else 0.0)   # stops at the plate
            if holding:
                with self.io.lock:
                    self.plate.attach(*self.io.tcp())
            else:
                print("[pp]   (sim: the plate is not between the fingers, closed on nothing)")
            return True
        # real robot
        if not self.enabled:
            print(f"[pp]   (gripper {action} skipped: --dry-run / --no-gripper)")
            ok = True
        elif action == "open":
            ok = self.client.open(width, cfg.GRIPPER_SPEED)
        else:                                   # "grasp" / "close": just close, never stop the task
            self.client.close(force, cfg.GRIPPER_SPEED)   # the Franka reports FAILED if it closes fully: ignored
            ok = True
        # keep the drawn plate in sync with the real gripper
        if action == "open" and self.plate.attached:
            self.plate.release()
        elif action in ("grasp", "close") and ok and self.plate.between_fingers(*self._tcp()):
            self.plate.attach(*self._tcp())
        return ok

    def close(self):
        if self.client is not None:
            self.client.node.destroy_node()     # rclpy itself is shut down by RosIO.close()


# ---------------------------------------------------------------------- #
def close_io(io):
    """io.close(), but for ROS let the spin thread finish first (else rclpy aborts at exit)."""
    if hasattr(io, "executor"):
        io.executor.shutdown()
        io._spin.join(timeout=2.0)
        io.node.destroy_node()
        if io.rclpy.ok():                     # Ctrl+C may already have shut rclpy down
            io.rclpy.shutdown()
    else:
        io.close()


class HandMountedSDF:
    """The learned joint-space SDF was trained on fr3.xml, whose hand is turned 90 deg about the
    flange axis w.r.t. the real FR3 (see fix_hand_mount). Turning joint 7 by the same angle turns
    the hand back (link 7 itself is close to round), so the SDF is evaluated at q7 + mount fix:
    then Gamma sees the hand as it really is. q7 is wrapped to [-pi, pi], within 0.13 rad of the
    SDF's training range. The gradient w.r.t. q is unchanged by the shift."""

    def __init__(self, dist, shift_rad):
        self.dist, self.shift = dist, shift_rad

    def _q(self, q):
        q = np.array(q, dtype=float, copy=True)
        q[..., 6] = (q[..., 6] + self.shift + np.pi) % (2 * np.pi) - np.pi
        return q

    def __call__(self, q, centers, radii):
        return self.dist(self._q(q), centers, radii)

    def batch(self, Q, centers, radii):
        return self.dist.batch(self._q(Q), centers, radii)


def correct_sdf_hand(runner, shift_deg):
    """Apply HandMountedSDF to the control and MPC distances of a JointSpaceOARunner."""
    if abs(shift_deg) < 1e-3:
        return
    s = np.deg2rad(shift_deg)
    runner.dist_ctrl = HandMountedSDF(runner.dist_ctrl, s)
    if getattr(runner, "dist_mpc", None) is not None:
        runner.dist_mpc = HandMountedSDF(runner.dist_mpc, s)
        if getattr(runner, "planner", None) is not None:
            runner.planner.distance = runner.dist_mpc.batch


def record_goals():
    """--record: hand-guide the robot (any controller running, e.g. gravity compensation), press
    Enter, and get a GOALS entry. q is read by joint NAME (fr3_joint1..7), exactly as the task reads
    it; xyz / quat is the gripper centre in the Franka EE frame (same as GOALS "xyz" / "quat")."""
    ik = GripperIK()                        # first: a failure here must not leave rclpy running
    io = make_ros_io(dry_run=True)          # read only, publishes nothing
    print("[pp] record: hand-guide the robot, then type a goal name + Enter (empty name = quit)")
    try:
        while True:
            name = input("goal name> ").strip()
            if not name:
                break
            t0 = time.monotonic()
            q, age = io.get_q()
            while (q is None or age > 0.5) and time.monotonic() - t0 < 3.0:
                time.sleep(0.05)
                q, age = io.get_q()
            if q is None or age > 0.5:
                print(f"[pp]   no fresh joint states on {cfg.JOINT_STATE_TOPIC}"
                      " - is the bringup running?")
                continue
            q = np.asarray(q, float)
            bad = [i + 1 for i in range(7) if not cfg.Q_MIN[i] <= q[i] <= cfg.Q_MAX[i]]
            x, R = ik.fk(q)
            quat = mat_to_quat_xyzw(R)
            print(f'    "{name}": {{"q": [{", ".join(f"{v:.4f}" for v in q)}]}},')
            print(f'    "{name}": {{"xyz": [{", ".join(f"{v:.4f}" for v in x)}], '
                  f'"quat": [{", ".join(f"{v:.4f}" for v in quat)}]}},')
            if bad:
                print(f"[pp]   WARNING joint(s) {bad} outside the FR3 limits?!")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        close_io(io)


def plan(task, goals, ik, q_start, runner):
    """Joint-space attractors of every move (IK), checked before anything moves.
    Returns a list of steps: ("move", name, kind, [q waypoints], [xyz waypoints]) / ("gripper", ...) / ("wait", s)."""
    steps, ok = [], True
    q_prev = np.asarray(q_start, float)
    x_prev, R_prev = ik.fk(q_prev)
    print("[pp] plan (quat = x, y, z, w of the Franka end-effector frame):")
    for item in task:
        kind = item[0]
        if kind in ("gripper", "wait"):
            steps.append(item)
            print(f"       {kind:7s} {item[1]}" + (f" {item[2]}" if len(item) > 2 else ""))
            continue
        name = item[1]
        g = goals[name]
        if "q" in g:
            q_goal = np.asarray(g["q"], float)
            bad = [i for i in range(7) if not cfg.Q_MIN[i] <= q_goal[i] <= cfg.Q_MAX[i]]
            if bad:
                print(f"[pp]   {name}: q is outside the FR3 joint limits at joint(s) "
                      + ", ".join(f"{i + 1} ({q_goal[i]:+.3f}, limits {cfg.Q_MIN[i]:+.3f}..{cfg.Q_MAX[i]:+.3f})"
                                  for i in bad)
                      + " -- not a pose of this robot (copy q from /NS_1/franka/joint_states, joint 1..7)")
                ok = False
            x_goal, R_goal = ik.fk(q_goal)
        else:
            x_goal, R_goal = np.asarray(g["xyz"], float), quat_xyzw_to_mat(g["quat"])
        if kind == "line":
            ang = np.arccos(np.clip((np.trace(R_prev.T @ R_goal) - 1) / 2, -1, 1))
            n = max(1, int(np.ceil(max(np.linalg.norm(x_goal - x_prev) / cfg.PP_LINE_STEP, ang / np.deg2rad(5)))))
            s = np.linspace(0, 1, n + 1)[1:]
            xs = [x_prev + si * (x_goal - x_prev) for si in s]
            Rs = [slerp_mat(R_prev, R_goal, si) for si in s]
        else:
            xs, Rs = [x_goal], [R_goal]
        qs, seed = [], q_prev
        for i, (x, Rg) in enumerate(zip(xs, Rs)):
            if "q" in g and i == len(xs) - 1:
                q, conv = q_goal, True
            else:
                q, conv = ik.solve(x, Rg, seed)
            if not conv:
                print(f"[pp]   IK failed for {name} at {np.round(x, 3)} (out of reach?)")
                ok = False
            if np.max(np.abs(q - seed)) > 0.5 and kind == "line":
                print(f"[pp]   WARNING {name}: joint jump {np.max(np.abs(q - seed)):.2f} rad along the line")
            qs.append(q)
            seed = q
        gam = runner.measured_gamma(qs[-1])
        flag = "" if gam > 0.005 else "   <-- INSIDE THE WALL MARGIN, unreachable: move the goal / box"
        ok &= gam > 0.005
        print(f"       {kind:7s} {name:10s} xyz {np.round(x_goal, 3)} quat {np.round(mat_to_quat_xyzw(R_goal), 3)}"
              f" | {len(qs):2d} point(s)"
              f" | Gamma at goal {100 * gam:5.1f} cm{flag}")
        if kind == "line" and len(qs) > 1:
            g_line = [runner.measured_gamma(qq) for qq in qs[:-1]]
            i_min = int(np.argmin(g_line))
            if g_line[i_min] <= 0.005:
                print(f"[pp]   {name}: the straight line goes THROUGH a wall (Gamma {100 * g_line[i_min]:.1f} cm at "
                      f"{np.round(xs[i_min], 3)}): the arm would stop there. Add a goal above / beside the wall "
                      f"(e.g. lift + pre_place) so the line passes over it")
                ok = False
        steps.append(("move", name, kind, qs, xs))
        q_prev, x_prev, R_prev = qs[-1], x_goal, R_goal
    return steps, ok


def main():
    # =================================================================== #
    # THE TASK (edit here). Goal names refer to GOALS at the top of the file.
    #   ("goto", goal)                     free motion, the DS + MPC find the way around the walls
    #   ("line", goal)                     straight line of the gripper from the previous goal
    #   ("gripper", "open")                open to GRIPPER_OPEN_WIDTH (hw_config) / ("gripper", "open", {"width": 0.05})
    #   ("gripper", "grasp") / ("gripper", "close")
    #                                      close with GRIPPER_FORCE (or {"force": 30}); no width check, it
    #                                      succeeds whatever the fingers close on
    #   ("wait", seconds)
    # =================================================================== #
    TASK = [
        ("gripper", "open"),
        # ("goto", "pre_grasp"),       # above the plate (empty hand: free motion)
        ("goto", "grasp"),           # straight down into the box, between the walls
        ("gripper", "grasp"),
        # ("line", "lift"),            # straight up out of the box
        ("goto", "pre_place"),       # over the left wall, plate carried (not in the collision model)
        ("goto", "place"),           # down to the table
        ("gripper", "open"),
        ("line", "retreat"),
        ("goto", "home"),
    ]
    # =================================================================== #

    ap = argparse.ArgumentParser(description="FR3: pick a plate from a box, place it outside (joint-space OA)")
    ap.add_argument("--backend", choices=["ros", "mujoco"], default="ros")
    ap.add_argument("--dry-run", action="store_true", help="ros: read the robot, compute, publish nothing")
    ap.add_argument("--record", action="store_true",
                    help="hand-guide the robot and print GOALS entries (q and xyz/quat); publishes nothing")
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--show-spheres", action="store_true", help="--viz: the sphere model of the walls (yellow)")
    ap.add_argument("--no-mpc", action="store_true")
    ap.add_argument("--no-gripper", action="store_true", help="ros: skip the gripper actions")
    ap.add_argument("--speed", type=float, default=None, help=f"rad/s (default {cfg.PP_DS_SPEED})")
    ap.add_argument("--mpc-device", default="cuda")
    ap.add_argument("--ctrl-device", default="cuda",
                    help="device of the control loop's Gamma: cuda (default, ~3 ms for 1000 wall spheres) or cpu "
                         "(~60 ms for 1000 spheres: the loop and the joint state reader cannot keep up)")
    args = ap.parse_args()

    if args.record:
        record_goals()
        return

    import torch
    if args.mpc_device == "cuda" and not torch.cuda.is_available():
        print("[pp] WARNING: CUDA not available, MPC on CPU (slow)")
        args.mpc_device = "cpu"
    if args.ctrl_device == "cuda" and not torch.cuda.is_available():
        print("[pp] WARNING: CUDA not available, control Gamma on CPU (slow with many wall spheres)")
        args.ctrl_device = "cpu"
    # 2 threads: with 4 the CPU thread pool falls asleep between the control steps and 1 in 20
    # Gamma calls took ~15 ms instead of ~1.5 ms (measured with 4 ms gaps, 300 wall spheres)
    torch.set_num_threads(2)

    from joint_space_oa_core import JointSpaceOARunner
    from joint_space_oa_node import MujocoIO, Viewer, spawn_list

    # the runner reads its settings from a config object: hw_config with this task's values
    tcfg = SimpleNamespace(**{k: v for k, v in vars(cfg).items() if not k.startswith("__")})
    tcfg.make_obstacles = cfg.make_cardboard_box
    tcfg.SAFETY_MARGIN, tcfg.HAND_MARGIN = cfg.PP_SAFETY_MARGIN, cfg.PP_HAND_MARGIN
    tcfg.DS_SPEED = cfg.PP_DS_SPEED
    tcfg.CONTROL_RATE = cfg.PP_CONTROL_RATE
    tcfg.MPC_SAMPLES, tcfg.MPC_HORIZON = cfg.PP_MPC_SAMPLES, cfg.PP_MPC_HORIZON
    tcfg.MPC_PERIOD = cfg.PP_MPC_PERIOD
    tcfg.Q_A = tcfg.Q_B = READY
    runner = JointSpaceOARunner(tcfg, use_mpc=not args.no_mpc, mpc_device=args.mpc_device, ctrl_device=args.ctrl_device,
                                speed=args.speed)
    ik = GripperIK()
    correct_sdf_hand(runner, ik.mount_fix_deg)
    if abs(ik.mount_fix_deg) > 1e-3:
        print(f"[pp] MuJoCo hand mount corrected by {ik.mount_fix_deg:.0f} deg about the flange axis to match the "
              f"real FR3 (fr3.xml link7 frame); goals are in the Franka end-effector frame; the learned SDF "
              f"is evaluated with the same correction")
    plate = Plate()
    walls = ", ".join(f"{s} {100 * w['length']:.1f}x{100 * w['breadth']:.1f}x{100 * w['height']:.1f}"
                      for s, w in cfg.CBOX_WALLS.items() if w.get("on", True))
    print(f"[pp] box {cfg.CBOX_SIZE} at {cfg.CBOX_CENTER_XY} yaw {cfg.CBOX_YAW_DEG} deg, walls (length x breadth x height cm) "
          f"{walls} -> {len(runner.centers)} spheres"
          f" | plate {cfg.PLATE_SIZE} | speed {runner.speed} rad/s | MPC "
          f"{'OFF' if args.no_mpc else 'ON (' + args.mpc_device + ')'} | control Gamma on {args.ctrl_device} | backend {args.backend}"
          f"{' DRY RUN' if args.dry_run else ''}")

    io = make_ros_io(args.dry_run) if args.backend == "ros" else make_sim_io(runner.obstacles, runner.obstacle_set, plate)
    t_wait = time.monotonic()
    while True:
        q, age = io.get_q()
        if q is not None and age < cfg.MAX_STATE_AGE:
            break
        if time.monotonic() - t_wait > 10.0:
            print(f"[pp] no joint states on {cfg.JOINT_STATE_TOPIC} after 10 s - is the robot bringup running?")
            close_io(io)
            return
        time.sleep(0.01)
    gamma0 = runner.measured_gamma(q)
    print(f"[pp] start q = {np.round(q, 3)} | Gamma(q) = {100 * gamma0:.1f} cm")

    steps, ok = plan(TASK, GOALS, ik, q, runner)
    if gamma0 < 0.0 or not ok:
        print("[pp] not starting: " + ("the robot is inside the wall margin" if gamma0 < 0 else "fix the plan above"))
        close_io(io)
        return

    gripper = Gripper(io, plate, ik, args.backend, enabled=not (args.dry_run or args.no_gripper))
    runner.ds = TaskDS(q, runner.speed)                # hold the start pose until the first move

    viewer = None
    if args.viz:
        viewer = Viewer.__new__(Viewer)                # the node's viewer, with the plate in the mirror model
        import mujoco as mj
        import mujoco.viewer
        from fr3_spawn import FR3
        from fr3_joint_space_oa import MPCOverlay
        viewer.mj, viewer.io, viewer.runner = mj, io, runner
        if isinstance(io, MujocoIO):
            viewer.model, viewer.data, viewer.mirror = io.model, io.data, False
        else:
            m = FR3(obstacles=spawn_list(runner.obstacles, runner.obstacle_set) + [plate.spawn()]).get_model()
            fix_hand_mount(m)
            viewer.model, viewer.mirror = m, True
            viewer.data = mj.MjData(m)
            plate_mocap = m.body_mocapid[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "plate")]
        viewer.overlay = MPCOverlay(viewer.model) if runner.use_mpc else None
        viewer._drawn_iteration = -1
        if isinstance(io, MujocoIO):
            with io.lock:
                viewer.viewer = mujoco.viewer.launch_passive(viewer.model, viewer.data)
        else:
            viewer.viewer = mujoco.viewer.launch_passive(viewer.model, viewer.data)
        with viewer.viewer.lock():
            viewer.viewer.cam.lookat[:] = [0.5, 0.05, 0.15]
            viewer.viewer.cam.distance, viewer.viewer.cam.azimuth, viewer.viewer.cam.elevation = 1.6, 145, -30
            viewer.viewer.opt.geomgroup[5] = int(args.show_spheres)

    runner.start(q)
    stop_flag = threading.Event()
    state = {"reason": None, "step": "start", "done": False}
    stats = {"overruns": 0, "steps": 0, "max_err": 0.0, "min_gamma_meas": np.inf, "contacts": 0,
             "plate_clear": np.inf, "moves": [], "max_age": 0.0}

    # ------------------------------------------------------------------ #
    def control_loop():
        dt = runner.dt
        t_next = time.perf_counter()
        last_print = 0.0
        try:
            while not stop_flag.is_set():
                q, age = io.get_q()
                stats["max_age"] = max(stats["max_age"], age)
                if age > cfg.PP_MAX_STATE_AGE:
                    state["reason"] = f"joint states are {1e3 * age:.0f} ms old"
                    break
                q_ref, qdot_ref = runner.step(None if args.dry_run else q)
                io.send(q_ref, qdot_ref)
                err = float(np.linalg.norm(q_ref - q))
                stats["max_err"] = max(stats["max_err"], err)
                if err > cfg.MAX_TRACK_ERROR and not args.dry_run:
                    state["reason"] = f"tracking error {err:.3f} rad > {cfg.MAX_TRACK_ERROR}"
                    break
                if stats["steps"] % 10 == 0:
                    gm = runner.measured_gamma(q)
                    stats["min_gamma_meas"] = min(stats["min_gamma_meas"], gm)
                    if gm < cfg.MIN_MEASURED_GAMMA and not args.dry_run:
                        state["reason"] = f"Gamma(measured q) = {100 * gm:.1f} cm"
                        break
                if isinstance(io, MujocoIO) and io.contacts():
                    stats["contacts"] += 1
                stats["steps"] += 1
                t = time.perf_counter()
                if t - last_print > 1.0:
                    last_print = t
                    last = runner.planner.last if runner.use_mpc else {}
                    print(f"[pp] {state['step']:24s} | goal dist {runner.ds.distance(runner.q_ref):.2f} rad"
                          f" | Gamma(q_ref) {100 * runner.info['gamma']:5.1f} cm ({runner.info['link']})"
                          f" | lambda_n {runner.info['lambda_n']:.2f}"
                          + (f" | kernels {len(runner.policy)} alpha {runner.info['alpha']:.2f} "
                             f"MPPI N={last.get('n_samples', 0)} {last.get('ms', 0.0):.0f} ms" if runner.use_mpc else "")
                          + f" | track err {err:.3f} rad")
                t_next += dt
                if t_next < time.perf_counter():
                    stats["overruns"] += 1
                    t_next = time.perf_counter()
                time.sleep(max(0.0, t_next - time.perf_counter()))
        except Exception as e:   # noqa: BLE001
            state["reason"] = f"exception in control loop: {e!r}"
        finally:
            io.hold()
            stop_flag.set()

    # ------------------------------------------------------------------ #
    def task_loop():
        try:
            for st in steps:
                if stop_flag.is_set():
                    return
                if st[0] == "wait":
                    state["step"] = f"wait {st[1]} s"
                    time.sleep(float(st[1]))
                    continue
                if st[0] == "gripper":
                    state["step"] = f"gripper {st[1]}"
                    print(f"[pp] >> gripper {st[1]}")
                    if not gripper(st[1], **(st[2] if len(st) > 2 else {})):
                        state["reason"] = f"gripper {st[1]} failed"
                        stop_flag.set()
                        return
                    continue
                _, name, kind, qs, xs = st
                print(f"[pp] >> {kind} {name}")
                t0 = time.monotonic()
                k = 0
                runner.ds.set_goal(qs[0], new_move=True, slow_radius=None if len(qs) == 1 else cfg.PP_WAYPOINT_TOL)
                t_conv = None
                while not stop_flag.is_set():
                    state["step"] = f"{kind} {name}" + (f" {k + 1}/{len(qs)}" if len(qs) > 1 else "")
                    with runner.lock:
                        q_ref = runner.q_ref.copy()
                    if k < len(qs) - 1:
                        if np.linalg.norm(q_ref - qs[k]) < cfg.PP_WAYPOINT_TOL:     # next point of the line
                            k += 1
                            last = k == len(qs) - 1
                            runner.ds.set_goal(qs[k], new_move=False,
                                               slow_radius=None if last else cfg.PP_WAYPOINT_TOL)
                    elif np.linalg.norm(q_ref - qs[k]) < cfg.PP_GOAL_TOL:
                        q_meas, _ = io.get_q()
                        tcp_err = np.linalg.norm(ik.fk(q_meas)[0] - xs[-1]) if not args.dry_run else 0.0
                        t_conv = t_conv or time.monotonic()
                        if tcp_err < cfg.PP_TCP_TOL:
                            break
                        if time.monotonic() - t_conv > cfg.PP_SETTLE_TIME:
                            print(f"[pp]   WARNING {name}: the gripper is {100 * tcp_err:.1f} cm from the goal "
                                  f"after {cfg.PP_SETTLE_TIME:.0f} s, continuing")
                            break
                    if time.monotonic() - t0 > cfg.PP_MOVE_TIMEOUT:
                        state["reason"] = f"{kind} {name} not reached after {cfg.PP_MOVE_TIMEOUT:.0f} s"
                        stop_flag.set()
                        return
                    if plate.attached:
                        stats["plate_clear"] = min(stats["plate_clear"], plate.wall_clearance())
                    time.sleep(0.01)
                if stop_flag.is_set():                  # stopped during the move (Ctrl+C, viewer, safety)
                    return
                runner.ds.reached += 1
                stats["moves"].append((f"{kind} {name}", time.monotonic() - t0))
                print(f"[pp]    reached {name} in {time.monotonic() - t0:.1f} s")
            state["done"] = True
            state["reason"] = "task done"
        except Exception as e:   # noqa: BLE001
            state["reason"] = f"exception in task: {e!r}"
        finally:
            stop_flag.set()

    ctrl = threading.Thread(target=control_loop, daemon=True)
    task = threading.Thread(target=task_loop, daemon=True)
    ctrl.start()
    task.start()
    try:
        while not stop_flag.is_set():
            if viewer is not None:
                if not viewer.running():
                    state["reason"] = "viewer closed"
                    break
                if viewer.mirror:
                    q, _ = io.get_q()
                    if q is not None and plate.attached:
                        plate.follow(*ik.fk(q))
                    plate.write(viewer.model, viewer.data, plate_mocap)
                viewer.update()
            time.sleep(1 / 20)
    except KeyboardInterrupt:
        state["reason"] = "Ctrl+C"
    stop_flag.set()
    ctrl.join(timeout=2.0)
    task.join(timeout=2.0)
    runner.stop()
    io.hold()
    print(f"\n[pp] stopped: {state['reason']} -> controller holds the current position")
    print("[pp] moves: " + ", ".join(f"{n} {t:.1f}s" for n, t in stats["moves"]))
    print(f"[pp] control steps {stats['steps']} ({stats['overruns']} overruns) | max track err "
          f"{stats['max_err']:.3f} rad | oldest joint state {1e3 * stats['max_age']:.0f} ms (limit {1e3 * cfg.PP_MAX_STATE_AGE:.0f})"
          f" | min Gamma(measured) {100 * stats['min_gamma_meas']:.1f} cm"
          + (f" | sim robot-wall contact steps {stats['contacts']}" if isinstance(io, MujocoIO) else "")
          + (f" | min plate-wall clearance while carried {100 * stats['plate_clear']:.1f} cm"
             if np.isfinite(stats["plate_clear"]) else ""))
    gripper.close()
    close_io(io)
    if viewer is not None:
        viewer.close()
        time.sleep(0.2)


if __name__ == "__main__":
    main()
