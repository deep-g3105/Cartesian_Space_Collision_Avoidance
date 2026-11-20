"""
hw_config.py

Everything you may want to change for the FR3 hardware run of the joint-space
obstacle avoidance (Koptev, Figueroa, Billard, IJRR 2024): attractors,
obstacle pose/size, speeds, safety margins, ROS topics, MPC settings.

All positions are in the ROBOT BASE frame (fr3_link0): x forward, y left,
z up, origin at the centre of the base flange on the table. The table is
NOT an obstacle in Gamma (same as in the MuJoCo simulation).
"""

import os

import numpy as np

from utils.joint_space_oa import BoxObstacle, CylinderObstacle, SphereObstacle, axis_angle_quat  # noqa: F401

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHECKPOINT = os.path.join(PROJECT_ROOT, "neural_sdf", "runs", "big_weighted", "best.pt")

# ---------------------------------------------------------------------- #
# task: same two attractors as the MuJoCo simulation (mj_sim/fr3_joint_space_oa.py).
# The robot first goes to Q_A, then cycles Q_B -> Q_A -> Q_B ...
# The hand sweeps an arc of radius ~0.6 m at z ~0.31 m in front of the robot.
# ---------------------------------------------------------------------- #
Q_A = np.array([-1.0, 0.3, 0.0, -2.0, 0.0, 2.3, 0.785])
Q_B = np.array([1.0, 0.3, 0.0, -2.0, 0.0, 2.3, 0.785])
SWITCH_TOL = 0.03          # rad, attractor reached -> switch to the other one

# ---------------------------------------------------------------------- #
# obstacle (hard-coded). Measure it on the real setup in the base frame.
# Default: an upright box 10 x 10 x 40 cm standing on the table, 0.62 m
# straight in front of the robot, in the middle of the hand's sweep. The
# plain modulation stops in front of it (local minimum); the MPC navigation
# kernels take the arm over / around it.
# Other examples (uncomment one):
#   CylinderObstacle("obstacle", [0.62, 0.0, 0.225], radius=0.03, half_height=0.225)   # pole, as the sim preset
#   SphereObstacle("obstacle", [0.52, -0.30, 0.26], radius=0.07)
# quat is (w, x, y, z); axis_angle_quat([0, 0, 1], yaw_rad) rotates about z.
# ---------------------------------------------------------------------- #
BOX_SIZE = np.array([0.04, 0.08, 0.32])                 # full size x, y, z [m]
BOX_CENTER = np.array([0.5561441390679808, -0.11645680434421572, BOX_SIZE[2] / 2])     # box standing on the table (z = half height)
BOX_YAW_DEG = 0.0

BOX_SIZE_1 = np.array([0.04, 0.04, 0.40])                 # full size x, y, z [m]
BOX_CENTER_1 = np.array([0.5239112480698912, 0.10708561085408518, BOX_SIZE_1[2] / 2])     # box standing on the table (z = half height)
BOX_YAW_DEG_1 = 0.0
# Gamma sees the obstacle as spheres of this radius filling its shell: larger -> fewer spheres
# (faster MPC) but a bigger conservative padding (0.03 m: 138 spheres, +2.2 cm padding for this box;
# 0.015 m default: 1024 spheres, +1.1 cm). check_scene.py prints both.
SPHERE_RADIUS = 0.03


def make_obstacles():
    return [
        BoxObstacle("extrusion_small", BOX_CENTER, BOX_SIZE / 2, quat=axis_angle_quat([0, 0, 1], np.deg2rad(BOX_YAW_DEG)),
                    sphere_radius=SPHERE_RADIUS),
        BoxObstacle("extrusion_big", BOX_CENTER_1, BOX_SIZE_1 / 2, quat=axis_angle_quat([0, 0, 1], np.deg2rad(BOX_YAW_DEG_1)),
                            sphere_radius=SPHERE_RADIUS),
        # CylinderObstacle("pole", [0.45, 0.40, 0.20], radius=0.03, half_height=0.20,
        #             sphere_radius=SPHERE_RADIUS),
    ]


# ---------------------------------------------------------------------- #
# motion + safety
# ---------------------------------------------------------------------- #
DS_SPEED = 0.4             # rad/s far from the attractor (sim uses 1.0; start slow on hardware)
MAX_QDOT = np.array([0.8, 0.8, 0.8, 0.8, 1.0, 1.0, 1.0])   # rad/s cap on the reference (FR3 limits ~2.6)
CONTROL_RATE = 250.0       # Hz, modulated DS + streaming to the impedance controller
SAFETY_MARGIN = 0.02       # m subtracted from every link's Gamma (learned SDF error ~1 cm + pose error)
HAND_MARGIN = 0.02         # m extra on the hand (gripper fingers are not in the learned SDF)

LEAD_SLOW = 0.05           # rad, reference governor: q_ref slows down when it leads the measured q by more,
LEAD_STOP = 0.12           # rad, ... and stops at this lead (Gamma is checked on q_ref, the robot must follow it)
MAX_TRACK_ERROR = 0.20     # rad, ||q_ref - q|| above this -> stop (robot is not following the reference)
MAX_STATE_AGE = 0.05       # s, joint states older than this -> stop
MIN_MEASURED_GAMMA = 0.0   # m, Gamma(q measured) below this -> stop

# ---------------------------------------------------------------------- #
# MPC (MPPI navigation kernels), runs in its own thread on the GPU
# ---------------------------------------------------------------------- #
MPC_SAMPLES = 32
MPC_HORIZON = 30
MPC_DT = 0.06              # s per roll-out step (H * dt = 1.8 s look-ahead at the slower hardware speed)
MPC_PERIOD = 0.05          # s between MPPI iterations (20 Hz target; it runs as fast as the GPU allows)

# ---------------------------------------------------------------------- #
# ROS 2 (franka_iitgn_bringup, namespace NS_1, iitgn_controllers/ImpedanceController)
# ---------------------------------------------------------------------- #
JOINT_STATE_TOPIC = "/NS_1/franka/joint_states"
COMMAND_TOPIC = "/impedance_command_joint"      # sensor_msgs/JointState, name[0] = "direct_track"
CONFIG_TOPIC = "/impedance_command_config"      # std_msgs/String, "stop" -> hold current position
JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]

# gains of the impedance controller (must match config/joint_space_oa_controllers.yaml;
# used by the MuJoCo preview backend so that it tracks like the real robot)
K_GAINS = np.array([300.0, 300.0, 300.0, 300.0, 125.0, 75.0, 25.0])
D_GAINS = np.array([21.0, 21.0, 21.0, 21.0, 7.0, 7.0, 3.5])
TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])

# FR3 joint limits (same as the IITGN controller)
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


# ====================================================================== #
# pick_place_box.py: pick a plate from inside an open cardboard box and place it outside
# (only used by pick_place_box.py; nothing above depends on it)
# The goal poses (gripper positions) and the task sequence are at the top / in main()
# of pick_place_box.py.
# ====================================================================== #
# cardboard box: rectangular, four walls, open top, standing on the table (its floor = table,
# not modelled). Box frame (yaw 0): x = away from the robot, y = to the robot's left.
#
#                 +y  "left"
#            +-------------------+
#   "back"   |                   |   "front"        (robot base is towards -x)
#   (-x)     |     centre        |   (+x)
#            +-------------------+
#                 -y  "right"
#
CBOX_SIZE = np.array([0.42, 0.43])         # OUTER footprint: length along x, width along y [m]
                                           # (only says WHERE the walls stand: each wall's outer face is on
                                           # this rectangle's edge, centred along its side)
CBOX_CENTER_XY = np.array([0.603073870261583, -0.05117371259948105])   # centre of the footprint on the table, robot base frame [m]
CBOX_YAW_DEG = 0.0                         # rotation of the box about z [deg]
# every wall on its own [m]:
#   length  = along the wall (front / back: along y, left / right: along x)
#   breadth = thickness of the wall (front / back: along x, left / right: along y)
#   height  = up from the table
#   on      = False removes the wall (e.g. a flap folded away)
# For a closed box: front / back length = CBOX_SIZE[1] (full width),
#                   left / right length = CBOX_SIZE[0] - front breadth - back breadth (fit between).
CBOX_WALLS = {
    "front": {"length": 0.45, "breadth": 0.015, "height": 0.50, "on": True},   # +x, far side
    "back":  {"length": 0.45, "breadth": 0.015, "height": 0.50, "on": True},   # -x, side facing the robot
    "left":  {"length": 0.43, "breadth": 0.015, "height": 0.50, "on": True},   # +y
    "right": {"length": 0.43, "breadth": 0.015, "height": 0.50, "on": True},   # -y
}
CBOX_SPHERE_RADIUS = 0.03                  # sphere model of the walls: walls thinner than 2 x this are modelled
                                           # 2 x this thick. 0.03: ~310 spheres, ~2.4 ms per Gamma, reaches ~3.8 cm
                                           # past the inner faces; 0.02: ~850 spheres, ~5.5 ms, ~2.4 cm.

# the plate, standing upright inside the box (only drawn in MuJoCo / carried in the sim; it is
# NOT an obstacle). The gripper closes across its thickness (box-frame x for yaw 0).
PLATE_SIZE = np.array([0.02, 0.15, 0.12])  # x (thickness), y (width), z (height) [m]
PLATE_CENTER_XY = np.array([0.55, -0.10])  # where it stands (on the table / box floor)
PLATE_YAW_DEG = 0.0

# margins / motion for this task (the hand works close to the walls: smaller than above)
PP_SAFETY_MARGIN = 0.015    # m on every link
PP_HAND_MARGIN = 0.01       # m extra on the hand
PP_DS_SPEED = 0.3           # rad/s
PP_CONTROL_RATE = 100.0     # Hz (150 Hz: half the steps were late with 1000 wall spheres + MPC + viewer)
PP_MAX_STATE_AGE = 0.15     # s, joint states older than this stop the task. MAX_STATE_AGE (50 ms) was hit by
                            # Python thread scheduling hiccups (control + MPC + viewer + ROS reader in one process),
                            # not by the robot; the impedance controller keeps tracking the last command meanwhile
PP_GOAL_TOL = 0.02          # rad, a goal is reached when ||q_ref - q_goal|| < this (and the robot follows)
PP_WAYPOINT_TOL = 0.05      # rad, same for the intermediate points of a straight-line ("line") move
PP_LINE_STEP = 0.03         # m, spacing of the intermediate points of a "line" move
PP_TCP_TOL = 0.01           # m, the MEASURED gripper must also be this close to the goal before a gripper action
PP_SETTLE_TIME = 3.0        # s, ... else continue after this long with a warning
PP_MOVE_TIMEOUT = 60.0      # s, a move that takes longer stops the task (robot holds)
PP_MPC_SAMPLES = 16         # MPPI for this task (the walls are many spheres: smaller batch than MPC_SAMPLES)
PP_MPC_HORIZON = 20
PP_MPC_PERIOD = 0.15        # s between MPPI iterations: the MPC thread shares the CPU (Python GIL) with the
                            # control loop; back-to-back iterations slowed the 'goto' moves ~3x

# gripper (franka_gripper actions, see hardware/gripper.py)
GRIPPER_OPEN_WIDTH = 0.08   # m
GRIPPER_FORCE = 20.0        # N, grasp force
GRIPPER_SPEED = 0.05        # m/s


def make_cardboard_box():
    """The walls of the cardboard box (CBOX_WALLS with on = True) as obstacles, robot base frame."""
    lx, ly = CBOX_SIZE[:2]
    w = CBOX_WALLS
    yaw = np.deg2rad(CBOX_YAW_DEG)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    quat = axis_angle_quat([0, 0, 1], yaw)
    L = {s: w[s]["length"] for s in w}
    B = {s: w[s]["breadth"] for s in w}
    geometry = {   # side: (centre xy in the box frame, half size x, y)
        "front": ([+(lx - B["front"]) / 2, 0.0], [B["front"] / 2, L["front"] / 2]),
        "back": ([-(lx - B["back"]) / 2, 0.0], [B["back"] / 2, L["back"] / 2]),
        "left": ([0.0, +(ly - B["left"]) / 2], [L["left"] / 2, B["left"] / 2]),
        "right": ([0.0, -(ly - B["right"]) / 2], [L["right"] / 2, B["right"] / 2]),
    }
    out = []
    for side, (c, half_xy) in geometry.items():
        if not w[side].get("on", True):
            continue
        h = w[side]["height"]
        xy = CBOX_CENTER_XY + R @ np.asarray(c)
        out.append(BoxObstacle(f"box_wall_{side}", [xy[0], xy[1], h / 2], [half_xy[0], half_xy[1], h / 2],
                               quat=quat, sphere_radius=CBOX_SPHERE_RADIUS, rgba=(0.72, 0.53, 0.30, 1.0)))
    return out


# ====================================================================== #
# joint_space_dynamic_oa_node.py: the same Q_A <-> Q_B task, avoiding ONE MOVING object whose
# pose comes from an ArUco marker topic (only used by that script; nothing above depends on it)
# ====================================================================== #
DYN_MARKER_TOPIC = "/aruco/marker_base"     # marker centre, geometry_msgs/PointStamped, robot base frame
DYN_MARKER_MSG = "point"                    # "point": geometry_msgs/PointStamped, "pose": geometry_msgs/PoseStamped
DYN_MARKER_IN_BASE_FRAME = True             # False: the marker is published in the camera frame and is mapped
DYN_T_BASE_CAMERA = np.eye(4)               # with this camera pose in the robot base frame (4x4, hand-eye
                                            # calibration). PLACEHOLDER: identity
DYN_USE_MARKER_YAW = False                  # "pose" only: the object turns with the marker about the base z axis
                                            # (yaw = direction of the marker x axis projected on the table)

# the object carrying the marker
DYN_OBJECT = "box"                          # "box" | "cylinder" | "sphere"
DYN_OBJECT_SIZE = [0.09, 0.09, 0.26]        # box: full x, y, z | cylinder: [diameter, height] | sphere: [diameter] [m]
                                            # (box 9 x 9 cm footprint, 26 cm tall, standing upright on the table)
DYN_MARKER_OFFSET = [-0.045, 0.0, 0.055]    # object CENTRE relative to the marker centre, in the object frame [m]
                                            # z +0.085: measured correction, the box showed up below the table
                                            # with z = 0 (marker not at the face's mid-height / marker z bias)
                                            # Marker at the centre of the FRONT face = the face AWAY from the robot
                                            # (+x of the base frame, yaw 0). The box centre is half the depth
                                            # (0.09 / 2) behind it, towards the robot (-x), at the same height.
                                            # Assumes the box faces are aligned with the base x / y axes.
                                            # (DYN_USE_MARKER_YAW = True would rotate this by the yaw of the marker
                                            # x axis, which lies ALONG the face: then use [0, +0.045, 0] instead.)
DYN_SPHERE_RADIUS = 0.03                    # sphere model of the object (smaller: tighter, more spheres)
DYN_INITIAL_POS = [0.52, 0.15, 0.13]        # object centre before the first marker message / for --marker sim
                                            # (z = 0.26 / 2: standing on the table)

# tracking
DYN_MARKER_TIMEOUT = 0.5    # s without a marker message -> stop (robot holds). 0: keep using the last pose
DYN_FILTER = 0.4            # low-pass on the marker: 1 = raw, smaller = smoother but more lag
DYN_MAX_JUMP = 0.30         # m, a marker jump larger than this between two messages is ignored (detection glitch)
DYN_KERNEL_RESET = 0.05     # m, MPC navigation kernels are dropped once the object moved this far since they
                            # were made (they were planned around the old position)
DYN_KEEP_STATIC = False     # True: also avoid the static obstacles of make_obstacles()

# evasion (not in the paper, whose modulation assumes static obstacles: it only stops motion TOWARDS an
# obstacle, so an object moved INTO the arm reaches it). When the object approaches (its motion makes
# Gamma shrink) and is closer than DYN_EVADE_DIST, the arm moves away along grad Gamma to cancel that.
DYN_EVADE = True
DYN_EVADE_DIST = 0.20       # m, Gamma below which the arm gives way to an approaching object (full at Gamma 0)
DYN_EVADE_GAIN = 2.0        # >1: the arm moves away a bit faster than the object approaches
DYN_VEL_FILTER = 0.3        # low-pass on the estimated object velocity (1 = raw)

# --marker sim (no camera): the object moves sinusoidally around DYN_INITIAL_POS
DYN_SIM_AMPLITUDE = [0.0, 0.2, 0.2]        # m, per axis
DYN_SIM_FREQUENCY = 0.2                    # Hz


def make_dynamic_object(pos=None, quat=(1.0, 0.0, 0.0, 0.0)):
    """The marker-tracked object as an obstacle (centre pos, base frame)."""
    pos = np.asarray(DYN_INITIAL_POS if pos is None else pos, float)
    s = np.asarray(DYN_OBJECT_SIZE, float)
    kw = dict(quat=quat, sphere_radius=DYN_SPHERE_RADIUS, rgba=(0.2, 0.5, 0.9, 1.0))
    if DYN_OBJECT == "box":
        return BoxObstacle("marker_object", pos, s[:3] / 2, **kw)
    if DYN_OBJECT == "cylinder":
        return CylinderObstacle("marker_object", pos, radius=s[0] / 2, half_height=s[1] / 2, **kw)
    if DYN_OBJECT == "sphere":
        return SphereObstacle("marker_object", pos, radius=s[0] / 2, **kw)
    raise ValueError(f"DYN_OBJECT must be box, cylinder or sphere, not {DYN_OBJECT!r}")
