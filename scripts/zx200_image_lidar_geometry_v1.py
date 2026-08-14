#!/usr/bin/env python3

from pathlib import Path
import csv
import math

import cv2
import numpy as np

import rosbag2_py
from rclpy.serialization import deserialize_message

from sensor_msgs.msg import Image, CameraInfo, PointCloud2
from geometry_msgs.msg import PoseStamped
from tf2_msgs.msg import TFMessage


# ============================================================
# MODE
#
# "validate"
#   -> TP1～TP5をRTK-GNSSと比較
#
# "interactive"
#   -> 画像をクリック
#      P: Point mode    -> E,N,H
#      D: Distance mode -> 2点間距離
# ============================================================

MODE = "interactive"


# ============================================================
# Bag / Image
# ============================================================

BAG_PATH = Path(
    "/media/ryoyasato/USB/2026_07_30/18_00~/"
    "rosbag2_2026_07_30-18_45_55"
)

IMAGE_INDEX = 6

CLICK_CSV = Path(
    "/home/ryoyasato/ros2_ws/analysis/"
    "2026_07_30_generalization_validation/"
    "18_45_55_clicks.csv"
)

OUTPUT_DIR = Path(
    "/home/ryoyasato/ros2_ws/analysis/"
    "zx200_image_lidar_geometry_v1/"
    "18_45_55_image006"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Fixed Camera / World registration
# ============================================================

FIXED_DE = +0.353125
FIXED_DN = -0.095000
FIXED_DH = -1.5234375
FIXED_DYAW_DEG = -1.240625

TIME_OFFSET_SEC = +0.124


# ============================================================
# Multi-frame LiDAR
#
# nearest frame ±2
# total = 5 frames
# ============================================================

NUM_LIDAR_FRAMES = 5


# ============================================================
# Topics
# ============================================================

IMAGE_TOPIC = "/zx200/image_raw"
CAMERA_INFO_TOPIC = "/zx200/camera_info"
GLOBAL_POSE_TOPIC = "/zx200/global_pose"

TF_TOPIC = "/tf"
TF_STATIC_TOPIC = "/tf_static"

LIDAR_TOPIC = "/zx200/livox/lidar_stamp_fixed"


# ============================================================
# Frames
# ============================================================

SWING_PARENT = "track_link"
SWING_CHILD = "body_link"

LIVOX_PARENT = "body_link"
LIVOX_CHILD = "zx200/livox_frame"

CAMERA_PARENT = "zx200/livox_frame"
CAMERA_CHILD = "zx200/camera1"


# ============================================================
# RTK-GNSS Ground Truth
#
# X = E
# Y = N
# Z = H
#
# IMPORTANT:
# RTK is used ONLY in validate mode after estimation.
# It is never used to determine the LiDAR surface.
# ============================================================

RTK_POINTS = {

    "TP1_R": [21421.921, 14072.191, 28.779],
    "TP1_L": [21422.823, 14072.335, 28.734],

    "TP2_R": [21424.439, 14072.398, 28.632],
    "TP2_L": [21425.309, 14072.569, 28.623],

    "TP3_R": [21427.087, 14073.014, 28.643],
    "TP3_C": [21428.007, 14073.169, 28.679],
    "TP3_L": [21428.893, 14073.296, 28.742],

    "TP4_R": [21430.054, 14073.509, 28.686],
    "TP4_L": [21430.972, 14073.603, 28.714],

    "TP5_R": [21432.826, 14073.900, 28.725],
    "TP5_L": [21433.708, 14073.948, 28.688],
}


STAKE_ORDER = [
    "TP1_R",
    "TP1_L",
    "TP2_R",
    "TP2_L",
    "TP3_R",
    "TP3_C",
    "TP3_L",
    "TP4_R",
    "TP4_L",
    "TP5_R",
    "TP5_L",
]


# ============================================================
# Camera mechanical -> OpenCV optical
#
# Xopt = -Ycam
# Yopt = -Zcam
# Zopt = +Xcam
# ============================================================

R_OPT_FROM_CAMERA = np.array(
    [
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
        [1.0,  0.0,  0.0],
    ],
    dtype=np.float64
)


# ============================================================
# Surface extraction parameters
# ============================================================

PIXEL_RADII = [
    20,
    25,
    35,
    50,
    70,
    90,
    120,
]

MIN_IMAGE_POINTS = 30


RAY_THRESHOLDS_M = [
    0.06,
    0.08,
    0.12,
    0.18,
    0.25,
    0.35,
]

MIN_RAY_POINTS = 20


DEPTH_CLUSTER_GAP_M = 0.18

MIN_CLUSTER_POINTS = 10


RANSAC_THRESHOLD_M = 0.025

RANSAC_ITERATIONS = 800

MIN_PLANE_INLIERS = 8


# ============================================================
# Candidate-plane scoring
# ============================================================

SCORE_DEPTH_SCALE_M = 0.10
SCORE_RAY_SCALE_M = 0.10
SCORE_PLANE_SCALE_M = 0.015

# PCA:
# s2/s1 is small when points are almost a line.
TARGET_S2_S1 = 0.08


# ============================================================
# Utility
# ============================================================

def normalize_frame(name):
    return name.lstrip("/")


def stamp_to_sec(stamp):

    return (
        float(stamp.sec)
        +
        float(stamp.nanosec)*1e-9
    )


def rms(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    return math.sqrt(
        float(
            np.mean(
                values**2
            )
        )
    )


def normalize_quaternion(q):

    q = np.asarray(
        q,
        dtype=np.float64
    )

    n = np.linalg.norm(q)

    if n < 1e-12:
        raise RuntimeError("Invalid quaternion")

    return q/n


def quaternion_to_rotation_matrix(q):

    x, y, z, w = normalize_quaternion(q)

    return np.array(
        [
            [
                1-2*(y*y+z*z),
                2*(x*y-z*w),
                2*(x*z+y*w)
            ],
            [
                2*(x*y+z*w),
                1-2*(x*x+z*z),
                2*(y*z-x*w)
            ],
            [
                2*(x*z-y*w),
                2*(y*z+x*w),
                1-2*(x*x+y*y)
            ],
        ],
        dtype=np.float64
    )


def make_transform(t, q):

    T = np.eye(
        4,
        dtype=np.float64
    )

    T[:3, :3] = (
        quaternion_to_rotation_matrix(q)
    )

    T[:3, 3] = np.asarray(
        t,
        dtype=np.float64
    )

    return T


def Rz_deg(deg):

    a = math.radians(deg)

    c = math.cos(a)
    s = math.sin(a)

    return np.array(
        [
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64
    )


def quaternion_slerp(q0, q1, alpha):

    q0 = normalize_quaternion(q0)
    q1 = normalize_quaternion(q1)

    dot = float(
        np.dot(
            q0,
            q1
        )
    )

    if dot < 0.0:

        q1 = -q1
        dot = -dot


    dot = np.clip(
        dot,
        -1.0,
        1.0
    )


    if dot > 0.9995:

        return normalize_quaternion(
            q0
            +
            alpha*(q1-q0)
        )


    theta = math.acos(dot)

    s = math.sin(theta)


    return (
        math.sin((1-alpha)*theta)/s*q0
        +
        math.sin(alpha*theta)/s*q1
    )


def interpolate_pose(
    times,
    positions,
    quaternions,
    target
):

    times = np.asarray(
        times,
        dtype=np.float64
    )

    positions = np.asarray(
        positions,
        dtype=np.float64
    )

    quaternions = np.asarray(
        quaternions,
        dtype=np.float64
    )


    order = np.argsort(times)

    times = times[order]
    positions = positions[order]
    quaternions = quaternions[order]


    i = np.searchsorted(
        times,
        target
    )


    if i <= 0:
        return positions[0], quaternions[0]

    if i >= len(times):
        return positions[-1], quaternions[-1]


    i0 = i-1
    i1 = i


    dt = (
        times[i1]
        -
        times[i0]
    )


    if dt <= 0.0:
        return positions[i0], quaternions[i0]


    alpha = (
        target-times[i0]
    ) / dt


    p = (
        (1-alpha)*positions[i0]
        +
        alpha*positions[i1]
    )


    q = quaternion_slerp(
        quaternions[i0],
        quaternions[i1],
        alpha
    )


    return p, q


def interpolate_transform(
    times,
    translations,
    quaternions,
    target
):

    p, q = interpolate_pose(
        times,
        translations,
        quaternions,
        target
    )

    return make_transform(
        p,
        q
    )


# ============================================================
# Image conversion
# ============================================================

def image_msg_to_bgr(msg):

    raw = np.frombuffer(
        bytes(msg.data),
        dtype=np.uint8
    )

    encoding = msg.encoding.lower()


    if encoding == "bgr8":

        a = raw.reshape(
            msg.height,
            msg.step
        )

        a = a[:, :msg.width*3]

        return a.reshape(
            msg.height,
            msg.width,
            3
        ).copy()


    if encoding == "rgb8":

        a = raw.reshape(
            msg.height,
            msg.step
        )

        a = a[:, :msg.width*3]

        a = a.reshape(
            msg.height,
            msg.width,
            3
        )

        return cv2.cvtColor(
            a,
            cv2.COLOR_RGB2BGR
        )


    if encoding in (
        "uyvy",
        "yuv422_uyvy"
    ):

        a = raw.reshape(
            msg.height,
            msg.step
        )

        a = a[:, :msg.width*2]

        a = a.reshape(
            msg.height,
            msg.width,
            2
        )

        return cv2.cvtColor(
            a,
            cv2.COLOR_YUV2BGR_UYVY
        )


    if encoding in (
        "yuv422",
        "yuyv",
        "yuy2",
        "yuv422_yuy2"
    ):

        a = raw.reshape(
            msg.height,
            msg.step
        )

        a = a[:, :msg.width*2]

        a = a.reshape(
            msg.height,
            msg.width,
            2
        )

        return cv2.cvtColor(
            a,
            cv2.COLOR_YUV2BGR_YUY2
        )


    raise RuntimeError(
        f"Unsupported encoding: "
        f"{msg.encoding}"
    )


# ============================================================
# Read bag core
# ============================================================

def read_core():

    reader = rosbag2_py.SequentialReader()

    reader.open(
        rosbag2_py.StorageOptions(
            uri=str(BAG_PATH),
            storage_id="sqlite3"
        ),

        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr"
        )
    )


    image_times = []
    target_image = None

    camera_times = []
    camera_values = []

    global_times = []
    global_positions = []
    global_quaternions = []

    swing_times = []
    swing_translations = []
    swing_quaternions = []

    static_tf = {}

    image_index = 0


    while reader.has_next():

        topic, raw, _ = reader.read_next()


        if topic == IMAGE_TOPIC:

            msg = deserialize_message(
                raw,
                Image
            )

            image_times.append(
                stamp_to_sec(
                    msg.header.stamp
                )
            )

            if image_index == IMAGE_INDEX:
                target_image = msg

            image_index += 1


        elif topic == CAMERA_INFO_TOPIC:

            msg = deserialize_message(
                raw,
                CameraInfo
            )

            camera_times.append(
                stamp_to_sec(
                    msg.header.stamp
                )
            )

            K = np.asarray(
                msg.k,
                dtype=np.float64
            ).reshape(3,3)

            D = np.asarray(
                msg.d,
                dtype=np.float64
            )

            camera_values.append(
                (K, D)
            )


        elif topic == GLOBAL_POSE_TOPIC:

            msg = deserialize_message(
                raw,
                PoseStamped
            )

            p = msg.pose.position
            q = msg.pose.orientation

            qa = np.array(
                [
                    q.x,
                    q.y,
                    q.z,
                    q.w
                ],
                dtype=np.float64
            )


            if (
                abs(p.x) > 1e6
                or
                abs(p.y) > 1e6
                or
                abs(p.z) > 1e4
                or
                np.linalg.norm(qa) < 1e-6
            ):
                continue


            global_times.append(
                stamp_to_sec(
                    msg.header.stamp
                )
            )

            global_positions.append(
                [
                    p.x,
                    p.y,
                    p.z
                ]
            )

            global_quaternions.append(
                qa
            )


        elif topic == TF_TOPIC:

            msg = deserialize_message(
                raw,
                TFMessage
            )


            for tf in msg.transforms:

                parent = normalize_frame(
                    tf.header.frame_id
                )

                child = normalize_frame(
                    tf.child_frame_id
                )


                if (
                    parent == SWING_PARENT
                    and
                    child == SWING_CHILD
                ):

                    tr = tf.transform.translation
                    q = tf.transform.rotation

                    swing_times.append(
                        stamp_to_sec(
                            tf.header.stamp
                        )
                    )

                    swing_translations.append(
                        [
                            tr.x,
                            tr.y,
                            tr.z
                        ]
                    )

                    swing_quaternions.append(
                        [
                            q.x,
                            q.y,
                            q.z,
                            q.w
                        ]
                    )


        elif topic == TF_STATIC_TOPIC:

            msg = deserialize_message(
                raw,
                TFMessage
            )


            for tf in msg.transforms:

                parent = normalize_frame(
                    tf.header.frame_id
                )

                child = normalize_frame(
                    tf.child_frame_id
                )

                tr = tf.transform.translation
                q = tf.transform.rotation


                static_tf[
                    (
                        parent,
                        child
                    )
                ] = make_transform(
                    [
                        tr.x,
                        tr.y,
                        tr.z
                    ],
                    [
                        q.x,
                        q.y,
                        q.z,
                        q.w
                    ]
                )


    if target_image is None:
        raise RuntimeError("Target image not found")

    if len(camera_times) == 0:
        raise RuntimeError("CameraInfo not found")

    if len(global_times) == 0:
        raise RuntimeError("global_pose not found")

    if len(swing_times) == 0:
        raise RuntimeError("Swing TF not found")


    return {

        "image":
            target_image,

        "image_times":
            np.asarray(
                image_times,
                dtype=np.float64
            ),

        "camera_times":
            np.asarray(
                camera_times,
                dtype=np.float64
            ),

        "camera_values":
            camera_values,

        "global_times":
            np.asarray(
                global_times,
                dtype=np.float64
            ),

        "global_positions":
            np.asarray(
                global_positions,
                dtype=np.float64
            ),

        "global_quaternions":
            np.asarray(
                global_quaternions,
                dtype=np.float64
            ),

        "swing_times":
            np.asarray(
                swing_times,
                dtype=np.float64
            ),

        "swing_translations":
            np.asarray(
                swing_translations,
                dtype=np.float64
            ),

        "swing_quaternions":
            np.asarray(
                swing_quaternions,
                dtype=np.float64
            ),

        "static_tf":
            static_tf,
    }


# ============================================================
# Read N nearest LiDAR frames
# ============================================================

def read_lidar_frames(
    target_time
):

    reader = rosbag2_py.SequentialReader()

    reader.open(
        rosbag2_py.StorageOptions(
            uri=str(BAG_PATH),
            storage_id="sqlite3"
        ),

        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr"
        )
    )


    clouds = []


    while reader.has_next():

        topic, raw, _ = reader.read_next()

        if topic != LIDAR_TOPIC:
            continue


        msg = deserialize_message(
            raw,
            PointCloud2
        )


        t = stamp_to_sec(
            msg.header.stamp
        )


        clouds.append(
            (
                t,
                msg
            )
        )


    if not clouds:
        raise RuntimeError(
            "No LiDAR clouds"
        )


    times = np.asarray(
        [
            c[0]
            for c in clouds
        ]
    )


    center = int(
        np.argmin(
            np.abs(
                times-target_time
            )
        )
    )


    half = NUM_LIDAR_FRAMES//2

    start = max(
        0,
        center-half
    )

    end = min(
        len(clouds),
        start+NUM_LIDAR_FRAMES
    )


    start = max(
        0,
        end-NUM_LIDAR_FRAMES
    )


    selected = clouds[
        start:end
    ]


    return selected


# ============================================================
# PointCloud2 -> XYZ
# ============================================================

def pointcloud2_xyz(msg):

    endian = (
        ">"
        if msg.is_bigendian
        else "<"
    )


    dtype = np.dtype(
        {
            "names":
                [
                    "x",
                    "y",
                    "z"
                ],

            "formats":
                [
                    endian+"f4",
                    endian+"f4",
                    endian+"f4"
                ],

            "offsets":
                [
                    0,
                    4,
                    8
                ],

            "itemsize":
                msg.point_step,
        }
    )


    count = (
        msg.width
        *
        msg.height
    )


    raw = np.frombuffer(
        bytes(msg.data),
        dtype=dtype,
        count=count
    )


    xyz = np.column_stack(
        (
            raw["x"],
            raw["y"],
            raw["z"]
        )
    ).astype(
        np.float64
    )


    valid = np.all(
        np.isfinite(xyz),
        axis=1
    )


    return xyz[
        valid
    ]


# ============================================================
# Vehicle / sensor poses
# ============================================================

def body_rotation_at(
    fixed_rotation,
    data,
    t
):

    T_TRACK_BODY = (
        interpolate_transform(
            data["swing_times"],
            data["swing_translations"],
            data["swing_quaternions"],
            t
        )
    )


    return (
        fixed_rotation
        @
        T_TRACK_BODY[:3,:3]
    )


def camera_pose(
    fixed_position,
    fixed_rotation,
    data,
    camera_time,
    T_BODY_LIVOX,
    T_LIVOX_CAMERA
):

    R_WORLD_BODY = body_rotation_at(
        fixed_rotation,
        data,
        camera_time
    )


    R_BODY_LIVOX = (
        T_BODY_LIVOX[:3,:3]
    )

    t_BODY_LIVOX = (
        T_BODY_LIVOX[:3,3]
    )


    R_LIVOX_CAMERA = (
        T_LIVOX_CAMERA[:3,:3]
    )

    t_LIVOX_CAMERA = (
        T_LIVOX_CAMERA[:3,3]
    )


    R_WORLD_LIVOX = (
        R_WORLD_BODY
        @
        R_BODY_LIVOX
    )


    t_WORLD_LIVOX = (
        fixed_position
        +
        R_WORLD_BODY
        @
        t_BODY_LIVOX
    )


    R_WORLD_CAMERA = (
        R_WORLD_LIVOX
        @
        R_LIVOX_CAMERA
    )


    t_WORLD_CAMERA = (
        t_WORLD_LIVOX
        +
        R_WORLD_LIVOX
        @
        t_LIVOX_CAMERA
    )


    return (
        R_WORLD_CAMERA,
        t_WORLD_CAMERA
    )


def lidar_pose(
    fixed_position,
    fixed_rotation,
    data,
    lidar_time,
    T_BODY_LIVOX
):

    R_WORLD_BODY = body_rotation_at(
        fixed_rotation,
        data,
        lidar_time
    )


    R_BODY_LIVOX = (
        T_BODY_LIVOX[:3,:3]
    )

    t_BODY_LIVOX = (
        T_BODY_LIVOX[:3,3]
    )


    R_WORLD_LIDAR = (
        R_WORLD_BODY
        @
        R_BODY_LIVOX
    )


    t_WORLD_LIDAR = (
        fixed_position
        +
        R_WORLD_BODY
        @
        t_BODY_LIVOX
    )


    return (
        R_WORLD_LIDAR,
        t_WORLD_LIDAR
    )


# ============================================================
# Multi-frame motion compensated world cloud
# ============================================================

def build_multiframe_world_cloud(
    clouds,
    fixed_position,
    fixed_rotation,
    data,
    T_BODY_LIVOX
):

    all_world = []


    for frame_index, (
        lidar_time,
        msg
    ) in enumerate(clouds):


        xyz = pointcloud2_xyz(
            msg
        )


        (
            R_WORLD_LIDAR,
            t_WORLD_LIDAR

        ) = lidar_pose(

            fixed_position,
            fixed_rotation,

            data,

            lidar_time,

            T_BODY_LIVOX
        )


        world = (
            R_WORLD_LIDAR
            @
            xyz.T
        ).T


        world += (
            t_WORLD_LIDAR
        )


        all_world.append(
            world
        )


        print(
            f"LiDAR frame {frame_index}: "
            f"t={lidar_time:.9f}, "
            f"dt={lidar_time-camera_time:+.4f}s, "
            f"points={len(world)}"
        )


    return np.vstack(
        all_world
    )


# ============================================================
# World -> image
# ============================================================

def project_world_points(
    points_world,
    R_WORLD_CAMERA,
    t_WORLD_CAMERA,
    K,
    D
):

    camera = (
        R_WORLD_CAMERA.T
        @
        (
            points_world
            -
            t_WORLD_CAMERA
        ).T
    ).T


    optical = (
        R_OPT_FROM_CAMERA
        @
        camera.T
    ).T


    valid = (
        np.all(
            np.isfinite(optical),
            axis=1
        )
        &
        (
            optical[:,2]
            >
            0.1
        )
    )


    indices = np.where(
        valid
    )[0]


    optical = optical[
        valid
    ]


    uv, _ = cv2.projectPoints(

        optical.reshape(
            -1,
            1,
            3
        ),

        np.zeros((3,1)),
        np.zeros((3,1)),

        K,
        D
    )


    return (
        indices,
        uv.reshape(-1,2)
    )


# ============================================================
# Pixel -> world ray
# ============================================================

def pixel_to_world_ray(
    u,
    v,
    K,
    D,
    R_WORLD_CAMERA
):

    pixel = np.array(
        [[[
            float(u),
            float(v)
        ]]],
        dtype=np.float64
    )


    und = cv2.undistortPoints(
        pixel,
        K,
        D
    )[0,0]


    ray_optical = np.array(
        [
            und[0],
            und[1],
            1.0
        ],
        dtype=np.float64
    )


    ray_optical /= np.linalg.norm(
        ray_optical
    )


    ray_camera = (
        R_OPT_FROM_CAMERA.T
        @
        ray_optical
    )


    ray_world = (
        R_WORLD_CAMERA
        @
        ray_camera
    )


    ray_world /= np.linalg.norm(
        ray_world
    )


    return ray_world


# ============================================================
# Point -> Camera ray metrics
# ============================================================

def point_to_ray_metrics(
    points,
    origin,
    direction
):

    V = (
        points
        -
        origin
    )


    depth = (
        V
        @
        direction
    )


    closest = (
        origin
        +
        depth[:,None]
        *
        direction[None,:]
    )


    distance = np.linalg.norm(
        points
        -
        closest,
        axis=1
    )


    return (
        depth,
        distance
    )


# ============================================================
# Depth clustering
# ============================================================

def cluster_by_depth(
    points,
    depths,
    ray_distances
):

    if len(points) == 0:
        return []


    order = np.argsort(
        depths
    )


    points = points[order]
    depths = depths[order]
    ray_distances = ray_distances[order]


    clusters = []

    start = 0


    for i in range(
        1,
        len(points)
    ):

        if (
            depths[i]
            -
            depths[i-1]
            >
            DEPTH_CLUSTER_GAP_M
        ):

            clusters.append(
                (
                    points[start:i],
                    depths[start:i],
                    ray_distances[start:i]
                )
            )

            start = i


    clusters.append(
        (
            points[start:],
            depths[start:],
            ray_distances[start:]
        )
    )


    return [
        c
        for c in clusters
        if len(c[0])
        >=
        MIN_CLUSTER_POINTS
    ]


# ============================================================
# Plane fitting + PCA geometry
# ============================================================

def fit_plane_ransac(points):

    points = np.asarray(
        points,
        dtype=np.float64
    )


    if len(points) < MIN_PLANE_INLIERS:
        return None


    rng = np.random.default_rng(
        0
    )


    best_mask = None
    best_count = 0


    for _ in range(
        RANSAC_ITERATIONS
    ):

        idx = rng.choice(
            len(points),
            size=3,
            replace=False
        )


        p0, p1, p2 = (
            points[idx]
        )


        n = np.cross(
            p1-p0,
            p2-p0
        )


        nn = np.linalg.norm(n)


        if nn < 1e-8:
            continue


        n /= nn


        d = -np.dot(
            n,
            p0
        )


        distances = np.abs(
            points@n
            +
            d
        )


        mask = (
            distances
            <
            RANSAC_THRESHOLD_M
        )


        count = int(
            np.sum(mask)
        )


        if count > best_count:

            best_count = count
            best_mask = mask


    if (
        best_mask is None
        or
        best_count < MIN_PLANE_INLIERS
    ):
        return None


    inliers = points[
        best_mask
    ]


    centroid = np.mean(
        inliers,
        axis=0
    )


    centered = (
        inliers
        -
        centroid
    )


    _, singular, vh = np.linalg.svd(
        centered,
        full_matrices=False
    )


    normal = vh[-1]

    normal /= np.linalg.norm(
        normal
    )


    d = -np.dot(
        normal,
        centroid
    )


    residual = np.abs(
        inliers@normal
        +
        d
    )


    # --------------------------------------------------------
    # PCA spread
    # --------------------------------------------------------

    local = (
        centered
        @
        vh.T
    )


    spans = (
        np.max(
            local,
            axis=0
        )
        -
        np.min(
            local,
            axis=0
        )
    )


    if singular[0] > 1e-12:

        s2_s1 = (
            singular[1]
            /
            singular[0]
        )

    else:

        s2_s1 = 0.0


    if singular[1] > 1e-12:

        s3_s2 = (
            singular[2]
            /
            singular[1]
        )

    else:

        s3_s2 = 1.0


    return {

        "normal":
            normal,

        "d":
            d,

        "centroid":
            centroid,

        "count":
            len(inliers),

        "rms":
            rms(
                residual
            ),

        "s1":
            singular[0],

        "s2":
            singular[1],

        "s3":
            singular[2],

        "s2_s1":
            s2_s1,

        "s3_s2":
            s3_s2,

        "span1":
            spans[0],

        "span2":
            spans[1],

        "span3":
            spans[2],
    }


# ============================================================
# Ray-plane intersection
# ============================================================

def intersect_ray_plane(
    origin,
    ray,
    normal,
    d
):

    denom = float(
        np.dot(
            normal,
            ray
        )
    )


    if abs(denom) < 1e-8:
        return None


    lam = -(
        np.dot(
            normal,
            origin
        )
        +
        d
    ) / denom


    if lam <= 0.0:
        return None


    return (
        origin
        +
        lam*ray,
        float(lam)
    )


# ============================================================
# Surface estimation around one pixel
# ============================================================

def estimate_surface(
    u,
    v
):

    ray = pixel_to_world_ray(
        u,
        v,
        K,
        D,
        R_WORLD_CAMERA
    )


    # --------------------------------------------------------
    # Image-space candidate points
    # --------------------------------------------------------

    du = (
        PROJECTED_UV[:,0]
        -
        u
    )

    dv = (
        PROJECTED_UV[:,1]
        -
        v
    )


    pixel_distance = np.sqrt(
        du*du
        +
        dv*dv
    )


    chosen_pixel_radius = (
        PIXEL_RADII[-1]
    )


    image_mask = (
        pixel_distance
        <=
        chosen_pixel_radius
    )


    for radius in PIXEL_RADII:

        m = (
            pixel_distance
            <=
            radius
        )


        if (
            np.sum(m)
            >=
            MIN_IMAGE_POINTS
        ):

            chosen_pixel_radius = radius
            image_mask = m

            break


    points = (
        PROJECTED_WORLD[
            image_mask
        ]
    )


    if len(points) < MIN_CLUSTER_POINTS:

        return {
            "success":
                False,

            "reason":
                "too few image-space LiDAR points"
        }


    # --------------------------------------------------------
    # 3D Camera-ray proximity
    # --------------------------------------------------------

    depths, distances = (
        point_to_ray_metrics(
            points,
            t_WORLD_CAMERA,
            ray
        )
    )


    front = (
        depths > 0.0
    )


    points = points[
        front
    ]

    depths = depths[
        front
    ]

    distances = distances[
        front
    ]


    chosen_ray_radius = (
        RAY_THRESHOLDS_M[-1]
    )


    ray_mask = (
        distances
        <=
        chosen_ray_radius
    )


    for radius in RAY_THRESHOLDS_M:

        m = (
            distances
            <=
            radius
        )


        if (
            np.sum(m)
            >=
            MIN_RAY_POINTS
        ):

            chosen_ray_radius = radius
            ray_mask = m

            break


    points = points[
        ray_mask
    ]

    depths = depths[
        ray_mask
    ]

    distances = distances[
        ray_mask
    ]


    if len(points) < MIN_CLUSTER_POINTS:

        return {
            "success":
                False,

            "reason":
                "too few points near Camera ray"
        }


    # --------------------------------------------------------
    # Depth clustering
    # --------------------------------------------------------

    clusters = cluster_by_depth(
        points,
        depths,
        distances
    )


    if not clusters:

        return {
            "success":
                False,

            "reason":
                "no valid depth cluster"
        }


    candidates = []


    for (
        cluster_points,
        cluster_depth,
        cluster_ray_distance

    ) in clusters:


        plane = fit_plane_ransac(
            cluster_points
        )


        if plane is None:
            continue


        hit = intersect_ray_plane(
            t_WORLD_CAMERA,
            ray,
            plane["normal"],
            plane["d"]
        )


        if hit is None:
            continue


        point, hit_depth = hit


        median_depth = float(
            np.median(
                cluster_depth
            )
        )


        median_ray_distance = float(
            np.median(
                cluster_ray_distance
            )
        )


        depth_difference = abs(
            hit_depth
            -
            median_depth
        )


        # ----------------------------------------------------
        # Penalize almost-line-shaped point sets
        # ----------------------------------------------------

        if plane["s2_s1"] < TARGET_S2_S1:

            shape_penalty = (
                TARGET_S2_S1
                -
                plane["s2_s1"]
            ) / TARGET_S2_S1

            shape_penalty *= 2.0

        else:

            shape_penalty = 0.0


        score = (
            depth_difference
            /
            SCORE_DEPTH_SCALE_M
            +
            median_ray_distance
            /
            SCORE_RAY_SCALE_M
            +
            plane["rms"]
            /
            SCORE_PLANE_SCALE_M
            +
            shape_penalty
        )


        candidates.append(
            {

                "point":
                    point,

                "plane":
                    plane,

                "score":
                    score,

                "depth_difference":
                    depth_difference,

                "median_depth":
                    median_depth,

                "hit_depth":
                    hit_depth,

                "median_ray_distance":
                    median_ray_distance,

                "cluster_points":
                    len(cluster_points),

                "pixel_radius":
                    chosen_pixel_radius,

                "ray_radius":
                    chosen_ray_radius,

                "cluster_count":
                    len(clusters),

                "ray":
                    ray,
            }
        )


    if not candidates:

        return {
            "success":
                False,

            "reason":
                "no valid plane candidate"
        }


    candidates.sort(
        key=lambda x: x["score"]
    )


    best = candidates[0]


    plane = best["plane"]


    ndot = abs(
        float(
            np.dot(
                plane["normal"],
                ray
            )
        )
    )


    ndot = np.clip(
        ndot,
        0.0,
        1.0
    )


    ray_plane_angle = math.degrees(
        math.asin(
            ndot
        )
    )


    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    if (
        plane["rms"] < 0.012
        and
        plane["s2_s1"] >= 0.08
        and
        best["depth_difference"] < 0.05
        and
        ray_plane_angle > 20.0
    ):

        confidence = "HIGH"


    elif (
        plane["rms"] < 0.025
        and
        plane["s2_s1"] >= 0.04
        and
        best["depth_difference"] < 0.10
    ):

        confidence = "MEDIUM"


    else:

        confidence = "LOW"


    best[
        "success"
    ] = True


    best[
        "confidence"
    ] = confidence


    best[
        "ray_plane_angle"
    ] = ray_plane_angle


    return best


# ============================================================
# Point measurement
# ============================================================

def estimate_world_point(
    u,
    v
):

    result = estimate_surface(
        u,
        v
    )


    return result


# ============================================================
# Distance measurement
#
# Important:
# The TWO rays are intersected with ONE shared LiDAR plane.
#
# For narrow tape / geological-layer thickness measurement
# this is more stable than fitting separate planes.
# ============================================================

def estimate_distance(
    uv1,
    uv2
):

    midpoint = (
        (
            uv1[0]
            +
            uv2[0]
        ) / 2.0,

        (
            uv1[1]
            +
            uv2[1]
        ) / 2.0
    )


    surface = estimate_surface(
        midpoint[0],
        midpoint[1]
    )


    if not surface["success"]:

        return {
            "success":
                False,

            "reason":
                surface["reason"]
        }


    plane = surface[
        "plane"
    ]


    ray1 = pixel_to_world_ray(
        uv1[0],
        uv1[1],
        K,
        D,
        R_WORLD_CAMERA
    )


    ray2 = pixel_to_world_ray(
        uv2[0],
        uv2[1],
        K,
        D,
        R_WORLD_CAMERA
    )


    hit1 = intersect_ray_plane(
        t_WORLD_CAMERA,
        ray1,
        plane["normal"],
        plane["d"]
    )


    hit2 = intersect_ray_plane(
        t_WORLD_CAMERA,
        ray2,
        plane["normal"],
        plane["d"]
    )


    if (
        hit1 is None
        or
        hit2 is None
    ):

        return {
            "success":
                False,

            "reason":
                "ray-plane intersection failed"
        }


    P1 = hit1[0]
    P2 = hit2[0]


    distance = float(
        np.linalg.norm(
            P2-P1
        )
    )


    return {

        "success":
            True,

        "P1":
            P1,

        "P2":
            P2,

        "distance_m":
            distance,

        "distance_mm":
            distance*1000.0,

        "confidence":
            surface["confidence"],

        "plane_rms":
            plane["rms"],

        "s2_s1":
            plane["s2_s1"],
    }


# ============================================================
# Read validation clicks
# ============================================================

def read_clicks():

    clicks = {}


    with open(
        CLICK_CSV,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)


        for row in reader:

            clicks[
                row["name"]
            ] = np.array(
                [
                    float(row["u"]),
                    float(row["v"])
                ],
                dtype=np.float64
            )


    return clicks


# ============================================================
# VALIDATE MODE
# ============================================================

def run_validation():

    clicks = read_clicks()


    rows = []


    print()
    print(
        "=============================================================================================================="
    )

    print(
        f"{'TP':>8s}"
        f"{'Conf':>8s}"
        f"{'Pts':>7s}"
        f"{'Plane':>9s}"
        f"{'S2/S1':>9s}"
        f"{'dE':>9s}"
        f"{'dN':>9s}"
        f"{'dH':>9s}"
        f"{'Horiz':>10s}"
        f"{'3D':>10s}"
    )

    print(
        f"{'':>8s}"
        f"{'':>8s}"
        f"{'':>7s}"
        f"{'[mm]':>9s}"
        f"{'':>9s}"
        f"{'[m]':>9s}"
        f"{'[m]':>9s}"
        f"{'[m]':>9s}"
        f"{'[m]':>10s}"
        f"{'[m]':>10s}"
    )

    print(
        "--------------------------------------------------------------------------------------------------------------"
    )


    for name in STAKE_ORDER:


        if name not in clicks:
            continue


        uv = clicks[
            name
        ]


        result = estimate_world_point(
            uv[0],
            uv[1]
        )


        if not result["success"]:

            print(
                f"{name:>8s}"
                f"{'FAIL':>8s}  "
                f"{result['reason']}"
            )

            continue


        P = result[
            "point"
        ]


        true = np.asarray(
            RTK_POINTS[name],
            dtype=np.float64
        )


        error = (
            P
            -
            true
        )


        horizontal = math.hypot(
            error[0],
            error[1]
        )


        error3d = float(
            np.linalg.norm(
                error
            )
        )


        plane = result[
            "plane"
        ]


        plane_to_rtk = abs(
            float(
                np.dot(
                    plane["normal"],
                    true
                )
                +
                plane["d"]
            )
        )


        print(
            f"{name:>8s}"
            f"{result['confidence']:>8s}"
            f"{result['cluster_points']:7d}"
            f"{plane['rms']*1000:9.2f}"
            f"{plane['s2_s1']:9.3f}"
            f"{error[0]:9.4f}"
            f"{error[1]:9.4f}"
            f"{error[2]:9.4f}"
            f"{horizontal:10.4f}"
            f"{error3d:10.4f}"
        )


        rows.append(
            {
                "name":
                    name,

                "confidence":
                    result[
                        "confidence"
                    ],

                "estimated_E":
                    P[0],

                "estimated_N":
                    P[1],

                "estimated_H":
                    P[2],

                "rtk_E":
                    true[0],

                "rtk_N":
                    true[1],

                "rtk_H":
                    true[2],

                "dE":
                    error[0],

                "dN":
                    error[1],

                "dH":
                    error[2],

                "horizontal_error":
                    horizontal,

                "error_3d":
                    error3d,

                "plane_to_rtk":
                    plane_to_rtk,

                "plane_rms":
                    plane[
                        "rms"
                    ],

                "s2_s1":
                    plane[
                        "s2_s1"
                    ],

                "s3_s2":
                    plane[
                        "s3_s2"
                    ],

                "span1":
                    plane[
                        "span1"
                    ],

                "span2":
                    plane[
                        "span2"
                    ],

                "cluster_points":
                    result[
                        "cluster_points"
                    ],

                "pixel_radius":
                    result[
                        "pixel_radius"
                    ],

                "ray_radius":
                    result[
                        "ray_radius"
                    ],
            }
        )


    print()
    print(
        "============================================================"
    )

    print(
        "MULTI-FRAME 3D SUMMARY"
    )

    print(
        "============================================================"
    )

    print()


    if not rows:

        print(
            "No valid points."
        )

        return


    dE = np.asarray(
        [r["dE"] for r in rows]
    )

    dN = np.asarray(
        [r["dN"] for r in rows]
    )

    dH = np.asarray(
        [r["dH"] for r in rows]
    )

    horizontal = np.asarray(
        [
            r["horizontal_error"]
            for r in rows
        ]
    )

    error3d = np.asarray(
        [
            r["error_3d"]
            for r in rows
        ]
    )

    plane_rtk = np.asarray(
        [
            r["plane_to_rtk"]
            for r in rows
        ]
    )


    print(
        f"Valid TP              : "
        f"{len(rows)} / 11"
    )

    print(
        f"RMS dE                : "
        f"{rms(dE):.4f} m"
    )

    print(
        f"RMS dN                : "
        f"{rms(dN):.4f} m"
    )

    print(
        f"RMS dH                : "
        f"{rms(dH):.4f} m"
    )

    print(
        f"Horizontal RMS        : "
        f"{rms(horizontal):.4f} m"
    )

    print(
        f"3D RMS                : "
        f"{rms(error3d):.4f} m"
    )

    print(
        f"Mean 3D error         : "
        f"{np.mean(error3d):.4f} m"
    )

    print(
        f"Maximum 3D error      : "
        f"{np.max(error3d):.4f} m"
    )

    print(
        f"Plane -> RTK RMS      : "
        f"{rms(plane_rtk):.4f} m"
    )


    print()
    print(
        "Previous single-frame:"
    )

    print(
        "  Valid TP       = 8 / 11"
    )

    print(
        "  3D RMS         = 0.2274 m"
    )

    print(
        "  Plane->RTK RMS = 0.1640 m"
    )


    result_csv = (
        OUTPUT_DIR
        /
        "multiframe_validation.csv"
    )


    with open(
        result_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


    print()
    print(
        f"Saved: {result_csv}"
    )


# ============================================================
# INTERACTIVE MODE
# ============================================================

def run_interactive():

    # ========================================================
    # Precision measurement UI
    #
    # Main window:
    #   aspect ratio is preserved
    #
    # Every measurement click:
    #   overview click
    #      -> original-image ROI
    #      -> 8x zoom
    #      -> precise source-pixel selection
    # ========================================================

    DISPLAY_MAX_WIDTH = 1600

    ZOOM_RADIUS_SOURCE_PX = 70

    ZOOM_FACTOR = 8


    base_image = IMAGE_BGR.copy()

    source_h, source_w = (
        base_image.shape[:2]
    )


    # ========================================================
    # Main-display geometry
    # ========================================================

    display_scale = min(
        1.0,
        DISPLAY_MAX_WIDTH
        /
        source_w
    )


    display_w = int(
        round(
            source_w
            *
            display_scale
        )
    )

    display_h = int(
        round(
            source_h
            *
            display_scale
        )
    )


    print()
    print(
        "============================================================"
    )

    print(
        "PRECISION INTERACTIVE MODE"
    )

    print(
        "============================================================"
    )

    print()

    print(
        f"Source image : "
        f"{source_w} x {source_h}"
    )

    print(
        f"Source aspect: "
        f"{source_w/source_h:.5f}"
    )

    print(
        f"Display image: "
        f"{display_w} x {display_h}"
    )

    print(
        f"Display aspect: "
        f"{display_w/display_h:.5f}"
    )

    print()

    print(
        "Every measurement click is confirmed "
        "in an 8x source-pixel zoom window."
    )

    print()


    # ========================================================
    # Measurement log
    # ========================================================

    measurement_csv = (
        OUTPUT_DIR
        /
        "interactive_measurements.csv"
    )


    measurement_fields = [
        "type",

        "u1",
        "v1",

        "u2",
        "v2",

        "E1",
        "N1",
        "H1",

        "E2",
        "N2",
        "H2",

        "distance_m",
        "distance_mm",

        "confidence",

        "plane_rms_mm",
        "s2_s1",
    ]


    def append_measurement(row):

        exists = measurement_csv.exists()


        with open(
            measurement_csv,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=measurement_fields
            )


            if not exists:

                writer.writeheader()


            output = {
                key: ""
                for key in measurement_fields
            }

            output.update(
                row
            )

            writer.writerow(
                output
            )


    # ========================================================
    # Precise zoom selection
    #
    # An approximate click in the overview only determines
    # the ROI.
    #
    # The final coordinate is selected from the ORIGINAL
    # image pixels in an 8x enlarged view.
    # ========================================================

    def select_precise_pixel(
        approximate_u,
        approximate_v
    ):

        center_u = int(
            round(
                approximate_u
            )
        )

        center_v = int(
            round(
                approximate_v
            )
        )


        x0 = max(
            0,
            center_u
            -
            ZOOM_RADIUS_SOURCE_PX
        )

        x1 = min(
            source_w,
            center_u
            +
            ZOOM_RADIUS_SOURCE_PX
            +
            1
        )

        y0 = max(
            0,
            center_v
            -
            ZOOM_RADIUS_SOURCE_PX
        )

        y1 = min(
            source_h,
            center_v
            +
            ZOOM_RADIUS_SOURCE_PX
            +
            1
        )


        crop = base_image[
            y0:y1,
            x0:x1
        ].copy()


        crop_h, crop_w = (
            crop.shape[:2]
        )


        # ====================================================
        # Exact source-pixel zoom
        #
        # INTER_NEAREST:
        # one source pixel becomes a clear square block.
        # ====================================================

        zoomed_base = cv2.resize(
            crop,
            (
                crop_w
                *
                ZOOM_FACTOR,

                crop_h
                *
                ZOOM_FACTOR
            ),
            interpolation=cv2.INTER_NEAREST
        )


        zoom_window = (
            "PRECISION ZOOM"
        )


        # ====================================================
        # Selected pixel
        #
        # source_x/source_y are integer pixel indices.
        # Final coordinate is the pixel center:
        #
        #   u = source_x + 0.5
        #   v = source_y + 0.5
        # ====================================================

        state_zoom = {

            "source_x":
                center_u,

            "source_y":
                center_v,

            "clicked":
                False,

            "confirmed":
                False,

            "cancelled":
                False,
        }


        # ====================================================
        # Clamp selected point inside ROI/image
        # ====================================================

        def clamp_selection():

            state_zoom[
                "source_x"
            ] = max(
                x0,
                min(
                    x1-1,
                    state_zoom[
                        "source_x"
                    ]
                )
            )


            state_zoom[
                "source_y"
            ] = max(
                y0,
                min(
                    y1-1,
                    state_zoom[
                        "source_y"
                    ]
                )
            )


        # ====================================================
        # Mouse click:
        #
        # click only MOVES the candidate.
        # It does NOT immediately confirm.
        # ====================================================

        def zoom_callback(
            event,
            x,
            y,
            flags,
            param
        ):

            if event != cv2.EVENT_LBUTTONDOWN:
                return


            local_x = int(
                x
                //
                ZOOM_FACTOR
            )

            local_y = int(
                y
                //
                ZOOM_FACTOR
            )


            local_x = max(
                0,
                min(
                    crop_w-1,
                    local_x
                )
            )

            local_y = max(
                0,
                min(
                    crop_h-1,
                    local_y
                )
            )


            state_zoom[
                "source_x"
            ] = (
                x0
                +
                local_x
            )


            state_zoom[
                "source_y"
            ] = (
                y0
                +
                local_y
            )


            state_zoom[
                "clicked"
            ] = True


            clamp_selection()


        # ====================================================
        # Draw current candidate
        # ====================================================

        def make_zoom_view():

            view = zoomed_base.copy()


            source_x = state_zoom[
                "source_x"
            ]

            source_y = state_zoom[
                "source_y"
            ]


            local_x = (
                source_x
                -
                x0
            )

            local_y = (
                source_y
                -
                y0
            )


            # Center of selected source pixel in zoom image
            zx = int(
                (
                    local_x
                    +
                    0.5
                )
                *
                ZOOM_FACTOR
            )

            zy = int(
                (
                    local_y
                    +
                    0.5
                )
                *
                ZOOM_FACTOR
            )


            # ------------------------------------------------
            # Crosshair
            # ------------------------------------------------

            cv2.line(
                view,
                (
                    0,
                    zy
                ),
                (
                    view.shape[1]-1,
                    zy
                ),
                (
                    0,
                    0,
                    255
                ),
                1
            )


            cv2.line(
                view,
                (
                    zx,
                    0
                ),
                (
                    zx,
                    view.shape[0]-1
                ),
                (
                    0,
                    0,
                    255
                ),
                1
            )


            # ------------------------------------------------
            # Selected source-pixel rectangle
            # ------------------------------------------------

            left = int(
                local_x
                *
                ZOOM_FACTOR
            )

            top = int(
                local_y
                *
                ZOOM_FACTOR
            )


            right = (
                left
                +
                ZOOM_FACTOR
                -
                1
            )

            bottom = (
                top
                +
                ZOOM_FACTOR
                -
                1
            )


            cv2.rectangle(
                view,
                (
                    left,
                    top
                ),
                (
                    right,
                    bottom
                ),
                (
                    0,
                    255,
                    255
                ),
                2
            )


            # ------------------------------------------------
            # Information panel
            # ------------------------------------------------

            panel_h = 85


            panel = np.zeros(
                (
                    panel_h,
                    view.shape[1],
                    3
                ),
                dtype=np.uint8
            )


            precise_u = (
                source_x
                +
                0.5
            )

            precise_v = (
                source_y
                +
                0.5
            )


            cv2.putText(
                panel,
                (
                    f"source pixel = "
                    f"({precise_u:.1f}, "
                    f"{precise_v:.1f})"
                ),
                (
                    15,
                    28
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (
                    255,
                    255,
                    255
                ),
                2
            )


            cv2.putText(
                panel,
                (
                    "Mouse: select | "
                    "Arrows / WASD: 1 px | "
                    "Enter/Space: confirm | "
                    "ESC/Q: cancel"
                ),
                (
                    15,
                    62
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (
                    255,
                    255,
                    255
                ),
                1
            )


            return np.vstack(
                (
                    panel,
                    view
                )
            )


        # ====================================================
        # Open zoom window
        # ====================================================

        cv2.namedWindow(
            zoom_window,
            cv2.WINDOW_AUTOSIZE
        )


        cv2.setMouseCallback(
            zoom_window,
            zoom_callback
        )


        print()
        print(
            "Precision adjustment:"
        )

        print(
            "  Mouse click       : select candidate"
        )

        print(
            "  Arrow / W A S D   : move 1 source pixel"
        )

        print(
            "  Enter / Space     : confirm"
        )

        print(
            "  Q / ESC           : cancel"
        )

        print()


        # ====================================================
        # Key codes
        #
        # Linux/X11:
        # 65361 Left
        # 65362 Up
        # 65363 Right
        # 65364 Down
        #
        # Windows OpenCV codes are also included.
        # ====================================================

        KEY_LEFT = {
            65361,
            2424832,
        }

        KEY_UP = {
            65362,
            2490368,
        }

        KEY_RIGHT = {
            65363,
            2555904,
        }

        KEY_DOWN = {
            65364,
            2621440,
        }


        while True:

            view = make_zoom_view()


            cv2.imshow(
                zoom_window,
                view
            )


            # waitKeyEx is necessary for arrow keys
            key = cv2.waitKeyEx(
                20
            )


            if key == -1:
                continue


            # =================================================
            # LEFT
            # =================================================

            if (
                key in KEY_LEFT
                or
                key in (
                    ord("a"),
                    ord("A")
                )
            ):

                state_zoom[
                    "source_x"
                ] -= 1

                clamp_selection()


            # =================================================
            # RIGHT
            # =================================================

            elif (
                key in KEY_RIGHT
                or
                key in (
                    ord("d"),
                    ord("D")
                )
            ):

                state_zoom[
                    "source_x"
                ] += 1

                clamp_selection()


            # =================================================
            # UP
            # =================================================

            elif (
                key in KEY_UP
                or
                key in (
                    ord("w"),
                    ord("W")
                )
            ):

                state_zoom[
                    "source_y"
                ] -= 1

                clamp_selection()


            # =================================================
            # DOWN
            # =================================================

            elif (
                key in KEY_DOWN
                or
                key in (
                    ord("s"),
                    ord("S")
                )
            ):

                state_zoom[
                    "source_y"
                ] += 1

                clamp_selection()


            # =================================================
            # CONFIRM
            #
            # Enter:
            # 13 / 10
            #
            # Space:
            # 32
            # =================================================

            elif key in (
                13,
                10,
                32
            ):

                state_zoom[
                    "confirmed"
                ] = True

                break


            # =================================================
            # CANCEL
            # =================================================

            elif key in (
                27,
                ord("q"),
                ord("Q")
            ):

                state_zoom[
                    "cancelled"
                ] = True

                break


        cv2.destroyWindow(
            zoom_window
        )


        if state_zoom[
            "cancelled"
        ]:

            print(
                "Precision selection cancelled."
            )

            return None


        if not state_zoom[
            "confirmed"
        ]:

            return None


        precise_u = (
            state_zoom[
                "source_x"
            ]
            +
            0.5
        )


        precise_v = (
            state_zoom[
                "source_y"
            ]
            +
            0.5
        )


        print(
            f"CONFIRMED source pixel = "
            f"({precise_u:.1f}, "
            f"{precise_v:.1f})"
        )


        return (
            precise_u,
            precise_v
        )


    # ========================================================
    # UI state
    # ========================================================

    state = {

        "mode":
            "POINT",

        "distance_clicks":
            [],

        "annotations":
            [],

        # Approximate overview click.
        # Precise confirmation happens in main loop,
        # NOT inside OpenCV mouse callback.
        "pending_click":
            None,
    }


    window = (
        "ZX200 Image-LiDAR Geometry"
    )


    # ========================================================
    # Critical fix:
    #
    # WINDOW_AUTOSIZE prevents OpenCV/Qt from stretching
    # the shown image independently in X/Y.
    # ========================================================

    cv2.namedWindow(
        window,
        cv2.WINDOW_AUTOSIZE
    )


    # ========================================================
    # Redraw main image
    # ========================================================

    def redraw():

        canvas = base_image.copy()


        # ----------------------------------------------------
        # Completed annotations in SOURCE coordinates
        # ----------------------------------------------------

        for item in state[
            "annotations"
        ]:

            if item[
                "type"
            ] == "point":

                u, v = item[
                    "uv"
                ]


                p = (
                    int(
                        round(u)
                    ),
                    int(
                        round(v)
                    )
                )


                cv2.circle(
                    canvas,
                    p,
                    8,
                    (
                        0,
                        0,
                        255
                    ),
                    -1
                )


                text = (
                    f"E={item['P'][0]:.3f} "
                    f"N={item['P'][1]:.3f} "
                    f"H={item['P'][2]:.3f}"
                )


                cv2.putText(
                    canvas,
                    text,
                    (
                        p[0]+10,
                        p[1]-10
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (
                        0,
                        0,
                        255
                    ),
                    2
                )


            elif item[
                "type"
            ] == "distance":

                uv1 = item[
                    "uv1"
                ]

                uv2 = item[
                    "uv2"
                ]


                p1 = (
                    int(
                        round(
                            uv1[0]
                        )
                    ),

                    int(
                        round(
                            uv1[1]
                        )
                    )
                )


                p2 = (
                    int(
                        round(
                            uv2[0]
                        )
                    ),

                    int(
                        round(
                            uv2[1]
                        )
                    )
                )


                cv2.line(
                    canvas,
                    p1,
                    p2,
                    (
                        0,
                        255,
                        0
                    ),
                    3
                )


                midpoint = (
                    int(
                        (
                            p1[0]
                            +
                            p2[0]
                        )
                        /
                        2
                    ),

                    int(
                        (
                            p1[1]
                            +
                            p2[1]
                        )
                        /
                        2
                    )
                )


                cv2.putText(
                    canvas,
                    (
                        f"{item['distance_mm']:.1f} mm"
                    ),
                    midpoint,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (
                        0,
                        255,
                        0
                    ),
                    2
                )


        # ----------------------------------------------------
        # First Distance click waiting for second click
        # ----------------------------------------------------

        if len(
            state[
                "distance_clicks"
            ]
        ) == 1:

            uv = state[
                "distance_clicks"
            ][0]


            cv2.circle(
                canvas,
                (
                    int(
                        round(
                            uv[0]
                        )
                    ),

                    int(
                        round(
                            uv[1]
                        )
                    )
                ),
                10,
                (
                    0,
                    255,
                    255
                ),
                3
            )


        # ----------------------------------------------------
        # Resize ONCE with a single aspect-preserving scale
        # ----------------------------------------------------

        shown = cv2.resize(
            canvas,
            (
                display_w,
                display_h
            ),
            interpolation=cv2.INTER_AREA
        )


        # ----------------------------------------------------
        # UI header is drawn AFTER resize.
        #
        # Therefore it cannot alter source-pixel geometry.
        # ----------------------------------------------------

        cv2.rectangle(
            shown,
            (
                0,
                0
            ),
            (
                display_w,
                82
            ),
            (
                0,
                0,
                0
            ),
            -1
        )


        cv2.putText(
            shown,
            (
                f"MODE: "
                f"{state['mode']}"
            ),
            (
                20,
                32
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (
                255,
                255,
                255
            ),
            2
        )


        cv2.putText(
            shown,
            (
                "P:Point  D:Distance  "
                "R:Reset  Q:Quit  "
                "| click -> precision zoom"
            ),
            (
                20,
                66
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (
                255,
                255,
                255
            ),
            1
        )


        cv2.imshow(
            window,
            shown
        )


    # ========================================================
    # Main overview click
    #
    # IMPORTANT:
    # Do NOT measure directly here.
    #
    # This click only determines where to open the
    # source-resolution zoom ROI.
    # ========================================================

    def mouse_callback(
        event,
        x,
        y,
        flags,
        param
    ):

        if event != cv2.EVENT_LBUTTONDOWN:
            return


        # Ignore clicks on UI header
        if y < 82:
            return


        # Exact display -> source conversion.
        #
        # Use actual display dimensions rather than assuming
        # one scale value after integer rounding.
        u = (
            float(x)
            *
            source_w
            /
            display_w
        )

        v = (
            float(y)
            *
            source_h
            /
            display_h
        )


        state[
            "pending_click"
        ] = (
            u,
            v
        )


    cv2.setMouseCallback(
        window,
        mouse_callback
    )


    # ========================================================
    # Process a precise source pixel
    # ========================================================

    def process_precise_click(
        u,
        v
    ):

        # ====================================================
        # POINT MODE
        # ====================================================

        if state[
            "mode"
        ] == "POINT":

            result = estimate_world_point(
                u,
                v
            )


            print()
            print(
                "-----------------------------------------"
            )

            print(
                f"Pixel = "
                f"({u:.1f}, {v:.1f})"
            )


            if not result[
                "success"
            ]:

                print(
                    f"FAILED: "
                    f"{result['reason']}"
                )

                return


            P = result[
                "point"
            ]


            print(
                f"E = {P[0]:.4f} m"
            )

            print(
                f"N = {P[1]:.4f} m"
            )

            print(
                f"H = {P[2]:.4f} m"
            )

            print(
                f"Confidence = "
                f"{result['confidence']}"
            )

            print(
                f"Plane RMS = "
                f"{result['plane']['rms']*1000:.2f} mm"
            )

            print(
                f"PCA s2/s1 = "
                f"{result['plane']['s2_s1']:.3f}"
            )


            state[
                "annotations"
            ].append(
                {
                    "type":
                        "point",

                    "uv":
                        (
                            u,
                            v
                        ),

                    "P":
                        P,
                }
            )


            append_measurement(
                {
                    "type":
                        "point",

                    "u1":
                        u,

                    "v1":
                        v,

                    "E1":
                        P[0],

                    "N1":
                        P[1],

                    "H1":
                        P[2],

                    "confidence":
                        result[
                            "confidence"
                        ],

                    "plane_rms_mm":
                        result[
                            "plane"
                        ][
                            "rms"
                        ]
                        *
                        1000.0,

                    "s2_s1":
                        result[
                            "plane"
                        ][
                            "s2_s1"
                        ],
                }
            )


        # ====================================================
        # DISTANCE MODE
        # ====================================================

        else:

            state[
                "distance_clicks"
            ].append(
                (
                    u,
                    v
                )
            )


            print(
                f"Distance precise click "
                f"{len(state['distance_clicks'])}: "
                f"({u:.1f}, {v:.1f})"
            )


            if (
                len(
                    state[
                        "distance_clicks"
                    ]
                )
                <
                2
            ):

                return


            uv1 = state[
                "distance_clicks"
            ][0]

            uv2 = state[
                "distance_clicks"
            ][1]


            result = estimate_distance(
                uv1,
                uv2
            )


            print()
            print(
                "-----------------------------------------"
            )

            print(
                "DISTANCE MEASUREMENT"
            )


            if not result[
                "success"
            ]:

                print(
                    f"FAILED: "
                    f"{result['reason']}"
                )


            else:

                print(
                    f"Precise pixel 1 = "
                    f"({uv1[0]:.1f}, "
                    f"{uv1[1]:.1f})"
                )

                print(
                    f"Precise pixel 2 = "
                    f"({uv2[0]:.1f}, "
                    f"{uv2[1]:.1f})"
                )


                print(
                    f"P1 = "
                    f"{result['P1']}"
                )

                print(
                    f"P2 = "
                    f"{result['P2']}"
                )


                print(
                    f"Distance = "
                    f"{result['distance_m']:.4f} m"
                )

                print(
                    f"Distance = "
                    f"{result['distance_mm']:.1f} mm"
                )


                print(
                    f"Confidence = "
                    f"{result['confidence']}"
                )

                print(
                    f"Plane RMS = "
                    f"{result['plane_rms']*1000:.2f} mm"
                )

                print(
                    f"PCA s2/s1 = "
                    f"{result['s2_s1']:.3f}"
                )


                state[
                    "annotations"
                ].append(
                    {
                        "type":
                            "distance",

                        "uv1":
                            uv1,

                        "uv2":
                            uv2,

                        "distance_mm":
                            result[
                                "distance_mm"
                            ],
                    }
                )


                append_measurement(
                    {
                        "type":
                            "distance",

                        "u1":
                            uv1[0],

                        "v1":
                            uv1[1],

                        "u2":
                            uv2[0],

                        "v2":
                            uv2[1],

                        "E1":
                            result[
                                "P1"
                            ][0],

                        "N1":
                            result[
                                "P1"
                            ][1],

                        "H1":
                            result[
                                "P1"
                            ][2],

                        "E2":
                            result[
                                "P2"
                            ][0],

                        "N2":
                            result[
                                "P2"
                            ][1],

                        "H2":
                            result[
                                "P2"
                            ][2],

                        "distance_m":
                            result[
                                "distance_m"
                            ],

                        "distance_mm":
                            result[
                                "distance_mm"
                            ],

                        "confidence":
                            result[
                                "confidence"
                            ],

                        "plane_rms_mm":
                            result[
                                "plane_rms"
                            ]
                            *
                            1000.0,

                        "s2_s1":
                            result[
                                "s2_s1"
                            ],
                    }
                )


            state[
                "distance_clicks"
            ] = []


    # ========================================================
    # Main loop
    # ========================================================

    redraw()


    while True:

        key = (
            cv2.waitKey(20)
            &
            0xFF
        )


        # ----------------------------------------------------
        # Process overview click OUTSIDE callback
        # ----------------------------------------------------

        if state[
            "pending_click"
        ] is not None:

            approximate = state[
                "pending_click"
            ]

            state[
                "pending_click"
            ] = None


            precise = select_precise_pixel(
                approximate[0],
                approximate[1]
            )


            if precise is not None:

                process_precise_click(
                    precise[0],
                    precise[1]
                )


            redraw()


        # ----------------------------------------------------
        # Keyboard
        # ----------------------------------------------------

        if key == ord("q"):

            break


        elif key == ord("p"):

            state[
                "mode"
            ] = "POINT"

            state[
                "distance_clicks"
            ] = []

            print()
            print(
                "MODE -> POINT"
            )

            redraw()


        elif key == ord("d"):

            state[
                "mode"
            ] = "DISTANCE"

            state[
                "distance_clicks"
            ] = []

            print()
            print(
                "MODE -> DISTANCE"
            )

            redraw()


        elif key == ord("r"):

            state[
                "annotations"
            ] = []

            state[
                "distance_clicks"
            ] = []

            print()
            print(
                "Annotations reset."
            )

            redraw()


    cv2.destroyAllWindows()


    print()
    print(
        f"Measurement log: "
        f"{measurement_csv}"
    )



# ============================================================
# MAIN PREPARATION
# ============================================================

print()
print(
    "============================================================"
)

print(
    "ZX200 IMAGE + MULTI-FRAME LiDAR GEOMETRY V1"
)

print(
    "============================================================"
)

print()


DATA = read_core()


image_time_raw = float(
    DATA[
        "image_times"
    ][
        IMAGE_INDEX
    ]
)


camera_time = (
    image_time_raw
    +
    TIME_OFFSET_SEC
)


print(
    f"Image raw stamp      : "
    f"{image_time_raw:.9f}"
)

print(
    f"Physical camera time : "
    f"{camera_time:.9f}"
)


# ============================================================
# CameraInfo
# ============================================================

camera_index = int(
    np.argmin(
        np.abs(
            DATA[
                "camera_times"
            ]
            -
            image_time_raw
        )
    )
)


K, D = (
    DATA[
        "camera_values"
    ][
        camera_index
    ]
)


# ============================================================
# Freeze vehicle base at initial image
# ============================================================

initial_time = float(
    DATA[
        "image_times"
    ][0]
)


raw_position, raw_q = (
    interpolate_pose(
        DATA["global_times"],
        DATA["global_positions"],
        DATA["global_quaternions"],
        initial_time
    )
)


raw_rotation = (
    quaternion_to_rotation_matrix(
        raw_q
    )
)


fixed_position = (
    raw_position
    +
    np.array(
        [
            FIXED_DE,
            FIXED_DN,
            FIXED_DH
        ],
        dtype=np.float64
    )
)


fixed_rotation = (
    Rz_deg(
        FIXED_DYAW_DEG
    )
    @
    raw_rotation
)


print(
    f"Fixed base E,N,H     : "
    f"{fixed_position}"
)


# ============================================================
# Static transforms
# ============================================================

T_BODY_LIVOX = (
    DATA[
        "static_tf"
    ][
        (
            LIVOX_PARENT,
            LIVOX_CHILD
        )
    ]
)


T_LIVOX_CAMERA = (
    DATA[
        "static_tf"
    ][
        (
            CAMERA_PARENT,
            CAMERA_CHILD
        )
    ]
)


# ============================================================
# Camera pose
# ============================================================

(
    R_WORLD_CAMERA,
    t_WORLD_CAMERA

) = camera_pose(

    fixed_position,
    fixed_rotation,

    DATA,

    camera_time,

    T_BODY_LIVOX,
    T_LIVOX_CAMERA
)


print(
    f"Camera world E,N,H   : "
    f"{t_WORLD_CAMERA}"
)


# ============================================================
# Read 5 LiDAR frames
# ============================================================

LIDAR_FRAMES = read_lidar_frames(
    camera_time
)


print()
print(
    f"Selected LiDAR frames: "
    f"{len(LIDAR_FRAMES)}"
)

print()


# ============================================================
# Motion-compensated multi-frame world cloud
# ============================================================

MULTIFRAME_WORLD = (
    build_multiframe_world_cloud(

        LIDAR_FRAMES,

        fixed_position,
        fixed_rotation,

        DATA,

        T_BODY_LIVOX
    )
)


print()
print(
    f"Combined LiDAR XYZ   : "
    f"{len(MULTIFRAME_WORLD)}"
)


# ============================================================
# Project combined cloud into target camera
# ============================================================

(
    valid_indices,
    projected_uv

) = project_world_points(

    MULTIFRAME_WORLD,

    R_WORLD_CAMERA,
    t_WORLD_CAMERA,

    K,
    D
)


projected_world = (
    MULTIFRAME_WORLD[
        valid_indices
    ]
)


IMAGE_BGR = image_msg_to_bgr(
    DATA[
        "image"
    ]
)


inside = (
    (projected_uv[:,0] >= 0)
    &
    (
        projected_uv[:,0]
        <
        IMAGE_BGR.shape[1]
    )
    &
    (projected_uv[:,1] >= 0)
    &
    (
        projected_uv[:,1]
        <
        IMAGE_BGR.shape[0]
    )
)


PROJECTED_UV = (
    projected_uv[
        inside
    ]
)


PROJECTED_WORLD = (
    projected_world[
        inside
    ]
)


print(
    f"Projected in image   : "
    f"{len(PROJECTED_UV)}"
)


# ============================================================
# Execute mode
# ============================================================

if MODE == "validate":

    run_validation()


elif MODE == "interactive":

    run_interactive()


else:

    raise RuntimeError(
        f"Unknown MODE: {MODE}"
    )

