"""Record public T5 visibility evidence to stdout; runnable with python3 -u -.

Gazebo's go1_description/urdf/gazebo.xacro:118-135 configures p3d to
publish trunk with a header named 'odom'. The public model has no 'odom'
link: p3d reports the Gazebo world pose, not Participant odometry or TF.
The RGB topics/optical frames come from urdf/sensors/rgbd_camera.xacro
(27-55, 87-117); go1.urdf.xacro:97-118 selects the four auxiliary cameras.
CameraInfo must describe the actual raw image in its optical frame. The
record format carries K but not distortion, cropping or binning, so those
configurations, and images that no longer match the recorded calibration,
are not usable evidence. No RGB images are retained between callbacks.
"""

import json
import math
from functools import partial

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

CAMERAS = {
    'camera': 'camera_depth_optical_frame',
    'camera_left': 'camera_optical_left',
    'camera_right': 'camera_optical_right',
    'camera_chin': 'camera_optical_chin',
    'camera_rearDown': 'camera_optical_rearDown',
}


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def components(position, orientation):
    return [position.x, position.y, position.z], [
        orientation.x, orientation.y, orientation.z, orientation.w,
    ]


def emit(kind, **fields):
    print(json.dumps({'type': kind, **fields}, separators=(',', ':'), allow_nan=False), flush=True)


def reject_non_json_constant(value):
    raise ValueError(f'Not a JSON value: {value}')


class VisibilityProbe(Node):
    def __init__(self):
        super().__init__('t5_visibility_probe', enable_rosout=False, start_parameter_services=False)
        cv2.setNumThreads(1)
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.parameters = cv2.aruco.DetectorParameters_create()
        self.clock_ns = None
        self.has_pose = False
        self.ready = False
        self.info = {}
        self.calibrations = {}
        self.startup_notes = set()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        sensors = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Clock, '/clock', self.on_clock, sensors)
        self.create_subscription(String, '/aruco/detections', self.on_registration, 5)
        self.create_subscription(Odometry, '/odom/ground_truth', self.on_pose, sensors)
        for camera in CAMERAS:
            self.create_subscription(CameraInfo, f'/{camera}/camera_info', partial(self.on_info, camera), sensors)
            self.create_subscription(Image, f'/{camera}/image_raw', partial(self.on_image, camera), sensors)

    def maybe_ready(self):
        if not self.ready and self.clock_ns and self.has_pose and len(self.calibrations) == len(CAMERAS):
            self.ready = True
            emit('ready')

    def on_clock(self, msg):
        self.clock_ns = stamp_ns(msg.clock)
        if not self.ready:
            self.maybe_ready()

    def on_pose(self, msg):
        if msg.header.frame_id != 'odom' or msg.child_frame_id != 'trunk':
            return
        pose = msg.pose.pose
        xyz, quat = components(pose.position, pose.orientation)
        if not all(map(math.isfinite, (*xyz, *quat))) or not any(quat):
            return
        emit('pose', stamp_ns=stamp_ns(msg.header.stamp), xyz=xyz, quat=quat)
        self.has_pose = True
        self.maybe_ready()

    def on_registration(self, msg):
        received_ns = self.clock_ns
        if received_ns is None:
            return  # No simulation clock sample yet; do not invent a timestamp.
        try:
            data = json.loads(msg.data, parse_constant=reject_non_json_constant)
        except (ValueError, RecursionError):
            data = None
        ids = data.get('ids') if isinstance(data, dict) else None
        if isinstance(ids, list) and all(type(marker_id) is int for marker_id in ids):
            emit('registration', stamp_ns=received_ns, ids=ids)
        else:
            emit('invalid_registration', stamp_ns=received_ns)

    def note_camera(self, camera, reason, detail):
        key = camera, reason
        if camera not in self.calibrations and key not in self.startup_notes:
            self.startup_notes.add(key)
            self.get_logger().info(f'/{camera}: {detail}')

    def on_info(self, camera, msg):
        roi = msg.roi
        if (msg.header.frame_id != CAMERAS[camera] or not msg.width or not msg.height
                or not all(map(math.isfinite, msg.k)) or msg.k[0] <= 0 or msg.k[4] <= 0
                or msg.k[8] != 1 or any(msg.d) or msg.binning_x > 1 or msg.binning_y > 1
                or roi.x_offset or roi.y_offset or roi.do_rectify
                or roi.width not in (0, msg.width) or roi.height not in (0, msg.height)):
            self.info.pop(camera, None)
            self.note_camera(camera, 'calibration',
                             f'unsupported CameraInfo: frame={msg.header.frame_id}, size={msg.width}x{msg.height}, '
                             f'binning={msg.binning_x}x{msg.binning_y}, distortion={list(msg.d)}')
            return
        self.info[camera] = (msg.width, msg.height, tuple(msg.k))

    def on_image(self, camera, msg):
        info = self.info.get(camera)
        width, height, stride = msg.width, msg.height, msg.step
        if info is None:
            self.note_camera(camera, 'camera_info', 'RGB arrived before usable CameraInfo')
            return
        if (info[:2] != (width, height) or msg.header.frame_id != CAMERAS[camera]
                or msg.encoding != 'rgb8' or stride < width * 3 or len(msg.data) != height * stride):
            self.note_camera(camera, 'image',
                             f'RGB does not match calibration: {msg.header.frame_id}, {width}x{height}, {msg.encoding}')
            return
        recorded = self.calibrations.get(camera)
        if recorded is None:
            try:
                tf = self.tf.lookup_transform('trunk', msg.header.frame_id, Time()).transform
            except TransformException as exc:
                self.note_camera(camera, 'transform', f'waiting for optical transform ({exc})')
                return  # Static TF may arrive after the first image.
            xyz, quat = components(tf.translation, tf.rotation)
            if not all(map(math.isfinite, (*xyz, *quat))) or not any(quat):
                return
        elif recorded != info:
            return  # The contract has no way to version a camera's calibration.

        pixels = np.ndarray((height, width, 3), np.uint8, buffer=msg.data, strides=(stride, 3, 1))
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)
        markers = [] if ids is None else [
            {'id': int(marker_id), 'corners': points.reshape(4, 2).tolist()}
            for marker_id, points in zip(ids.flat, corners)
        ]
        if recorded is None:
            emit('camera', camera=camera, width=width, height=height, k=info[2], xyz=xyz, quat=quat)
            self.calibrations[camera] = info
        emit('frame', camera=camera, stamp_ns=stamp_ns(msg.header.stamp), markers=markers)
        self.maybe_ready()


def main():
    rclpy.init(args=['--ros-args', '--disable-external-lib-logs'])
    node = VisibilityProbe()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
