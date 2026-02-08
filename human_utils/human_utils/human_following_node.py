#!/usr/bin/env python3
"""
Human following: bbox -> 3D target -> sampling -> goal update (single node).
"""

from collections import deque
import math
import time
import threading
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.executors import MultiThreadedExecutor
from rclpy.duration import Duration

from geometry_msgs.msg import PoseStamped, Quaternion
from sensor_msgs.msg import CameraInfo, Image, CompressedImage
from vision_msgs.msg import BoundingBox2D
from nav2_msgs.action import NavigateToPose

import tf2_geometry_msgs  # noqa: F401
import tf2_ros
from inha_interfaces.action import FollowHuman


class HumanFollowingNode(Node):
    def __init__(self) -> None:
        super().__init__("human_following")

        # Parameters
        self.declare_parameter("bbox_topic", "/human_goal")
        self.declare_parameter("image_topic", "/camera/camera/color/image_raw/compressed")
        self.declare_parameter("image_encoding", "")
        self.declare_parameter("model_path", "/home/nvidia/sh2_ws/models/yolov8n.pt")
        self.declare_parameter("yolo_conf", 0.5)
        self.declare_parameter("yolo_class_id", 0)
        self.declare_parameter("yolo_device", "")
        self.declare_parameter("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/camera/aligned_depth_to_color/camera_info")
        self.declare_parameter("goal_topic", "/navigate_to_pose")
        self.declare_parameter("enable_nav_action", True)
        self.declare_parameter("bt_xml", "/home/nvidia/rby1_nav2/src/rby1_nav2/bt/following_bt.xml")

        self.declare_parameter("target_frame", "map")
        self.declare_parameter("base_frame", "base")
        self.declare_parameter("depth_units_divisor", 1000.0)
        self.declare_parameter("tf_timeout_sec", 0.1)
        self.declare_parameter("depth_buffer_seconds", 2.0)
        self.declare_parameter("roi_depth_mode", "center")  # median | center
        self.declare_parameter("bbox_image_topic", "/human_following/bbox_image")
        self.declare_parameter("max_target_distance", 10.0)
        self.declare_parameter("detection_log_interval_sec", 0.5)
        self.declare_parameter("detection_log_color", "green")

        # Load parameters
        self.bbox_topic = self.get_parameter("bbox_topic").value
        self.image_topic = self.get_parameter("image_topic").value
        self.image_encoding = self.get_parameter("image_encoding").value
        self.model_path = self.get_parameter("model_path").value
        self.yolo_conf = float(self.get_parameter("yolo_conf").value)
        self.yolo_class_id = int(self.get_parameter("yolo_class_id").value)
        self.yolo_device = self.get_parameter("yolo_device").value
        self.depth_topic = self.get_parameter("depth_topic").value
        self.camera_info_topic = self.get_parameter("camera_info_topic").value
        self.goal_topic = self.get_parameter("goal_topic").value
        self.enable_nav_action = bool(self.get_parameter("enable_nav_action").value)
        self.bt_xml = self.get_parameter("bt_xml").value

        self.target_frame = self.get_parameter("target_frame").value
        self.base_frame = self.get_parameter("base_frame").value
        self.depth_units_divisor = float(self.get_parameter("depth_units_divisor").value)
        self.tf_timeout_sec = float(self.get_parameter("tf_timeout_sec").value)
        self.depth_buffer_seconds = float(self.get_parameter("depth_buffer_seconds").value)
        self.roi_depth_mode = str(self.get_parameter("roi_depth_mode").value).lower()
        self.bbox_image_topic = self.get_parameter("bbox_image_topic").value
        self.max_target_distance = float(self.get_parameter("max_target_distance").value)
        self.detection_log_interval_sec = float(
            self.get_parameter("detection_log_interval_sec").value
        )
        self.detection_log_color = str(self.get_parameter("detection_log_color").value).lower()

        # Goal throttling
        self.goal_interval_sec = 0.5
        self.last_goal_time = self.get_clock().now()
        self._last_detect_log_time = self.get_clock().now()# - Duration(seconds=9999.0)
        self._last_no_detect_log_time = self.get_clock().now()# - Duration(seconds=9999.0)

        # TF
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Buffers / states
        self.depth_buffer = deque()
        self.camera_info: Optional[CameraInfo] = None

        # --- Race-free run token ---
        self._run_lock = threading.Lock()
        self._run_id = 0
        self.following_active = False

        self.current_state = "idle"
        self._follow_goal_handle = None

        # Nav action tracking
        self._nav_goal_handle = None
        self._nav_goal_run_id = None

        # Subs/Pubs/Actions
        qos = rclpy.qos.QoSProfile(depth=10)
        self.depth_sub = self.create_subscription(Image, self.depth_topic, self.on_depth, qos)
        self.info_sub = self.create_subscription(CameraInfo, self.camera_info_topic, self.on_info, qos)
        self.image_sub = self.create_subscription(CompressedImage, self.image_topic, self.on_image, qos)

        self.nav_client = ActionClient(self, NavigateToPose, self.goal_topic)
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_update", 10)
        self.bbox_pub = self.create_publisher(BoundingBox2D, self.bbox_topic, 10)
        self.debug_image_pub = self.create_publisher(Image, self.bbox_image_topic, 10)

        self.follow_server = ActionServer(
            self,
            FollowHuman,
            "nav/follow_human",
            execute_callback=self._execute_follow_human,
            goal_callback=self._on_follow_goal,
            cancel_callback=self._on_follow_cancel,
        )

        # YOLO
        self._load_yolo()

        self.get_logger().info(
            f"Human following node ready: bbox={self.bbox_topic} depth={self.depth_topic} "
            f"info={self.camera_info_topic} goal_action={self.goal_topic} "
            f"image={self.image_topic} model={self.model_path}"
        )

    # ---------------------------
    # Run token helpers
    # ---------------------------
    def _get_run_snapshot(self):
        with self._run_lock:
            return self.following_active, self._run_id

    def _invalidate_run_and_stop(self):
        """Stop following and invalidate any in-flight computations."""
        with self._run_lock:
            self.following_active = False
            self._run_id += 1
            rid = self._run_id
        return rid

    def _stop_following(self, state: str = "stopped") -> None:
        self._invalidate_run_and_stop()
        self._cancel_nav_goal()
        self._set_state(state)
        self._nav_goal_handle = None
        self._nav_goal_run_id = None

    def _start_new_run(self):
        """Start following and create a new run_id."""
        with self._run_lock:
            self.following_active = True
            self._run_id += 1
            rid = self._run_id
        return rid

    def _run_ok(self, rid: int) -> bool:
        with self._run_lock:
            return self.following_active and (rid == self._run_id)

    # ---------------------------
    # Subscribers
    # ---------------------------
    def on_depth(self, msg: Image) -> None:
        stamp = rclpy.time.Time.from_msg(msg.header.stamp)
        self.depth_buffer.append((stamp, msg))
        max_age = Duration(seconds=self.depth_buffer_seconds)
        while self.depth_buffer:
            if self.depth_buffer[-1][0] - self.depth_buffer[0][0] <= max_age:
                break
            self.depth_buffer.popleft()

    def on_info(self, msg: CameraInfo) -> None:
        self.camera_info = msg

    def _get_latest_depth(self) -> Optional[Image]:
        if not self.depth_buffer:
            return None
        return self.depth_buffer[-1][1]

    def on_image(self, msg: CompressedImage) -> None:
        active, rid = self._get_run_snapshot()
        if not active:
            return

        if self.camera_info is None:
            self._set_state("no_camera_info")
            self.get_logger().warn("No camera_info received yet; skipping")
            return
        if self.yolo is None:
            self._set_state("no_model")
            self.get_logger().warn("YOLO model not loaded; skipping")
            return

        image = self._decode_color(msg)
        if image is None:
            self._set_state("decode_color_failed")
            return

        bbox = self._infer_bbox(image)
        if bbox is None:
            self._set_state("no_bbox")
            self._log_no_detection()
            return

        # If cancelled while computing bbox, drop.
        if not self._run_ok(rid):
            return

        self.bbox_pub.publish(bbox)
        self._publish_debug_image(image, bbox, msg.header)
        self._log_detection(bbox)

        self._process_bbox(bbox, msg.header.stamp, rid)

    # ---------------------------
    # Core pipeline
    # ---------------------------
    def _process_bbox(self, msg: BoundingBox2D, stamp, rid: int) -> None:
        # Early stop
        if not self._run_ok(rid):
            return

        if self.camera_info is None:
            self.get_logger().warn("No camera_info received yet; skipping")
            return

        depth_msg = self._get_latest_depth()
        if depth_msg is None:
            self.get_logger().warn("No depth received yet; skipping")
            return

        depth = self._decode_depth(depth_msg)
        if depth is None:
            return

        depth_m = self._depth_to_meters(depth)
        if depth_m is None:
            return

        z_m = self._roi_depth(depth_m, msg)
        if z_m is None or z_m <= 0.0:
            self._set_state("no_depth")
            return
        if self.max_target_distance > 0.0 and z_m > self.max_target_distance:
            self._set_state("too_far")
            return

        # If cancelled mid-way, drop
        if not self._run_ok(rid):
            return

        info = self.camera_info
        if info.header.frame_id and depth_msg.header.frame_id and info.header.frame_id != depth_msg.header.frame_id:
            self.get_logger().warn(
                f"camera_info frame ({info.header.frame_id}) != depth frame ({depth_msg.header.frame_id}); "
                "ensure depth is aligned"
            )

        fx = info.k[0]
        fy = info.k[4]
        cx = info.k[2]
        cy = info.k[5]
        if fx <= 0.0 or fy <= 0.0:
            self.get_logger().warn("Invalid camera intrinsics fx=%.3f fy=%.3f", fx, fy)
            return

        if hasattr(msg.center, "x"):
            u = float(msg.center.x)
            v = float(msg.center.y)
        else:
            u = float(msg.center.position.x)
            v = float(msg.center.position.y)

        x = (u - cx) * z_m / fx
        y = (v - cy) * z_m / fy

        cam_pose = PoseStamped()
        cam_pose.header.stamp = rclpy.time.Time().to_msg()  # latest available TF time
        cam_pose.header.frame_id = info.header.frame_id or depth_msg.header.frame_id
        cam_pose.pose.position.x = float(x)
        cam_pose.pose.position.y = float(y)
        cam_pose.pose.position.z = float(z_m)
        cam_pose.pose.orientation.w = 1.0

        target_pose = self._transform_pose_latest(cam_pose)
        if target_pose is None:
            return

        # If cancelled after TF (expensive), drop
        if not self._run_ok(rid):
            return

        yaw = self._yaw_from_base_in_frame(target_pose.header.frame_id, target_pose)
        target_pose.pose.orientation = self._quaternion_from_yaw(yaw)
        target_pose.header.stamp = self.get_clock().now().to_msg()

        # Final gate: do not publish/send if cancelled
        if not self._run_ok(rid):
            return

        # 1) Always publish for monitoring (only if still valid run)
        self.goal_pub.publish(target_pose)

        # 2) Send Nav2 goal (throttled)
        now = self.get_clock().now()
        if self.enable_nav_action:
            time_diff = (now - self.last_goal_time).nanoseconds / 1e9
            if time_diff > self.goal_interval_sec:
                self._send_nav_goal(target_pose, rid)
                self.last_goal_time = now

        self._set_state("goal_sent")
        blue_prefix, blue_suffix = self._ansi_color_codes("blue")
        self.get_logger().info(f"{blue_prefix}Goal sent{blue_suffix}")

    # ---------------------------
    # YOLO / decoding
    # ---------------------------
    def _load_yolo(self) -> None:
        self.yolo = None
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            self.get_logger().warn(f"Failed to import ultralytics: {exc}")
            return
        try:
            self.yolo = YOLO(self.model_path)
            if self.yolo_device:
                self.yolo.to(self.yolo_device)
        except Exception as exc:
            self.get_logger().warn(f"Failed to load YOLO model '{self.model_path}': {exc}")
            self.yolo = None

    def _transform_pose_latest(self, pose: PoseStamped) -> Optional[PoseStamped]:
        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                pose.header.frame_id,
                rclpy.time.Time(),
                timeout=Duration(seconds=self.tf_timeout_sec),
            )
            return tf2_geometry_msgs.do_transform_pose_stamped(pose, transform)
        except Exception as exc:
            self.get_logger().warn(f"TF transform to target_frame failed: {exc}")
            return None

    # ---------------------------
    # Nav2 action
    # ---------------------------
    def _send_nav_goal(self, pose: PoseStamped, rid: int) -> None:
        if not self._run_ok(rid):
            return
        if self.current_state != "following":
            return

        if not self.nav_client.server_is_ready():
            self.get_logger().warn("NavigateToPose action server not ready")
            return

        goal = NavigateToPose.Goal()
        goal.pose = pose
        goal.behavior_tree = self.bt_xml

        future = self.nav_client.send_goal_async(goal)
        future.add_done_callback(lambda fut, _rid=rid: self._on_nav_goal_response(fut, _rid))

    def _on_nav_goal_response(self, future, rid: int) -> None:
        try:
            goal_handle = future.result()
        except Exception:
            goal_handle = None

        # If this response belongs to an old run, cancel it immediately.
        if goal_handle is not None and not self._run_ok(rid):
            try:
                goal_handle.cancel_goal_async()
            except Exception:
                pass
            return

        self._nav_goal_handle = goal_handle
        self._nav_goal_run_id = rid

    def _cancel_nav_goal(self) -> None:
        # Always cancel all goals
        try:
            if self._nav_goal_handle is not None:
                fut = self._nav_goal_handle.cancel_goal_async()
            else:
                if hasattr(self.nav_client, "cancel_all_goals_async"):
                    fut = self.nav_client.cancel_all_goals_async()
                else:
                    self.get_logger().warn(
                        "Nav2 goal cancel skipped: ActionClient has no cancel_all_goals_async"
                    )
                    return
            fut.add_done_callback(lambda _f: self.get_logger().info("Nav2 goal cancel requested."))
        except Exception as exc:
            self.get_logger().warn(f"Failed to request Nav2 goal cancel: {exc}")

    # ---------------------------
    # BBox inference
    # ---------------------------
    def _infer_bbox(self, image: np.ndarray) -> Optional[BoundingBox2D]:
        if self.yolo is None:
            return None
        try:
            results = self.yolo.predict(
                source=image,
                conf=self.yolo_conf,
                classes=[self.yolo_class_id],
                verbose=False,
            )
        except Exception as exc:
            self.get_logger().warn(f"YOLO inference failed: {exc}")
            return None

        if not results:
            return None
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return None

        candidates = []
        for b in r0.boxes:
            conf = float(b.conf.item()) if hasattr(b.conf, "item") else float(b.conf)
            xyxy = b.xyxy[0].tolist()
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            bbox = BoundingBox2D()
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            if hasattr(bbox.center, "x"):
                bbox.center.x = cx
                bbox.center.y = cy
            else:
                bbox.center.position.x = cx
                bbox.center.position.y = cy
            bbox.size_x = max(x2 - x1, 1.0)
            bbox.size_y = max(y2 - y1, 1.0)
            candidates.append((bbox, conf))

        if not candidates:
            return None

        depth_msg = self._get_latest_depth()
        if depth_msg is not None:
            depth = self._decode_depth(depth_msg)
            if depth is not None:
                depth_m = self._depth_to_meters(depth)
                if depth_m is not None:
                    best_bbox = None
                    best_z = None
                    for bbox, _conf in candidates:
                        z = self._roi_depth(depth_m, bbox)
                        if z is None or z <= 0.0:
                            continue
                        if best_z is None or z < best_z:
                            best_z = z
                            best_bbox = bbox
                    if best_bbox is not None:
                        return best_bbox

        best_bbox = max(candidates, key=lambda item: item[1])[0]
        return best_bbox

    # ---------------------------
    # Depth / Color decode
    # ---------------------------
    def _depth_to_meters(self, depth: np.ndarray) -> Optional[np.ndarray]:
        if depth.dtype == np.uint16:
            if self.depth_units_divisor <= 0.0:
                return None
            return depth.astype(np.float32) / self.depth_units_divisor
        if np.issubdtype(depth.dtype, np.floating):
            return depth.astype(np.float32)
        self.get_logger().warn(f"Unsupported depth dtype: {depth.dtype}")
        return None

    def _decode_depth(self, msg: Image) -> Optional[np.ndarray]:
        if msg.encoding not in ("16UC1", "32FC1", "16SC1"):
            self.get_logger().warn(f"Unsupported depth encoding: {msg.encoding}")
            return None
        dtype = np.uint16 if msg.encoding == "16UC1" else np.float32
        if msg.encoding == "16SC1":
            dtype = np.int16
        try:
            depth = np.frombuffer(msg.data, dtype=dtype).reshape((msg.height, msg.width))
            return depth
        except Exception as exc:
            self.get_logger().warn(f"Failed to decode depth image: {exc}")
            return None

    def _decode_color(self, msg: CompressedImage) -> Optional[np.ndarray]:
        encoding = (self.image_encoding or "").lower()
        if encoding and encoding not in ("rgb8", "bgr8"):
            self.get_logger().warn(f"Unsupported color encoding for compressed: {encoding}")
            return None
        try:
            data = np.frombuffer(msg.data, dtype=np.uint8)
            image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image_bgr is None:
                self.get_logger().warn("Failed to decode compressed color image")
                return None
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            return image_rgb
        except Exception as exc:
            self.get_logger().warn(f"Failed to decode compressed color image: {exc}")
            return None

    def _publish_debug_image(self, image: np.ndarray, bbox: BoundingBox2D, header) -> None:
        if image is None or image.size == 0:
            return
        h, w = image.shape[:2]
        if hasattr(bbox.center, "x"):
            cx = int(round(bbox.center.x))
            cy = int(round(bbox.center.y))
        else:
            cx = int(round(bbox.center.position.x))
            cy = int(round(bbox.center.position.y))
        sx = max(int(round(bbox.size_x)), 1)
        sy = max(int(round(bbox.size_y)), 1)

        xmin = max(cx - sx // 2, 0)
        xmax = min(cx + sx // 2, w - 1)
        ymin = max(cy - sy // 2, 0)
        ymax = min(cy + sy // 2, h - 1)
        if xmax < xmin or ymax < ymin:
            return

        debug = image.copy()
        color = (255, 0, 0)  # red in RGB
        debug[ymin:ymin + 1, xmin:xmax + 1, :3] = color
        debug[ymax:ymax + 1, xmin:xmax + 1, :3] = color
        debug[ymin:ymax + 1, xmin:xmin + 1, :3] = color
        debug[ymin:ymax + 1, xmax:xmax + 1, :3] = color

        out = Image()
        out.header = header
        out.height = debug.shape[0]
        out.width = debug.shape[1]
        out.encoding = "rgb8"
        out.is_bigendian = False
        out.step = out.width * 3
        out.data = debug[:, :, :3].astype(np.uint8).tobytes()
        self.debug_image_pub.publish(out)

    def _log_detection(self, bbox: BoundingBox2D) -> None:
        if self.detection_log_interval_sec <= 0.0:
            return
        now = self.get_clock().now()
        elapsed = (now - self._last_detect_log_time).nanoseconds / 1e9
        if elapsed < self.detection_log_interval_sec:
            return
        self._last_detect_log_time = now

        if hasattr(bbox.center, "x"):
            cx = float(bbox.center.x)
            cy = float(bbox.center.y)
        else:
            cx = float(bbox.center.position.x)
            cy = float(bbox.center.position.y)
        sx = float(bbox.size_x)
        sy = float(bbox.size_y)
        color_prefix, color_suffix = self._log_color_codes()
        self.get_logger().info(
            f"{color_prefix}Human detected:{color_suffix} center=({cx:.1f}, {cy:.1f}) "
            f"size=({sx:.1f}, {sy:.1f})"
        )

    def _log_no_detection(self) -> None:
        if self.detection_log_interval_sec <= 0.0:
            return
        now = self.get_clock().now()
        elapsed = (now - self._last_no_detect_log_time).nanoseconds / 1e9
        if elapsed < self.detection_log_interval_sec:
            return
        self._last_no_detect_log_time = now
        red_prefix, red_suffix = self._ansi_color_codes("red")
        self.get_logger().info(f"{red_prefix}No human detected{red_suffix}")

    def _log_color_codes(self) -> tuple:
        color_map = {
            "red": "31",
            "green": "32",
            "yellow": "33",
            "blue": "34",
            "magenta": "35",
            "cyan": "36",
            "white": "37",
            "gray": "90",
        }
        code = color_map.get(self.detection_log_color, "")
        if not code:
            return "", ""
        return f"\033[{code}m", "\033[0m"

    @staticmethod
    def _ansi_color_codes(color_name: str) -> tuple:
        color_map = {
            "red": "31",
            "green": "32",
            "yellow": "33",
            "blue": "34",
            "magenta": "35",
            "cyan": "36",
            "white": "37",
            "gray": "90",
        }
        code = color_map.get(color_name, "")
        if not code:
            return "", ""
        return f"\033[{code}m", "\033[0m"

    # ---------------------------
    # Geometry helpers
    # ---------------------------
    def _yaw_from_base_in_frame(self, frame_id: str, target_pose: PoseStamped) -> float:
        if not frame_id:
            return 0.0
        try:
            tf = self.tf_buffer.lookup_transform(
                frame_id,
                self.base_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=self.tf_timeout_sec),
            )
            bx = tf.transform.translation.x
            by = tf.transform.translation.y
            dx = target_pose.pose.position.x - bx
            dy = target_pose.pose.position.y - by
            return math.atan2(dy, dx)
        except Exception:
            return 0.0

    def _roi_depth(self, depth_m: np.ndarray, msg: BoundingBox2D) -> Optional[float]:
        h, w = depth_m.shape[:2]
        if hasattr(msg.center, "x"):
            cx = int(round(msg.center.x))
            cy = int(round(msg.center.y))
        else:
            cx = int(round(msg.center.position.x))
            cy = int(round(msg.center.position.y))
        sx = max(int(round(msg.size_x)), 1)
        sy = max(int(round(msg.size_y)), 1)

        xmin = max(cx - sx // 2, 0)
        xmax = min(cx + sx // 2, w - 1)
        ymin = max(cy - sy // 2, 0)
        ymax = min(cy + sy // 2, h - 1)
        if xmax < xmin or ymax < ymin:
            return None

        if self.roi_depth_mode == "center":
            z = float(depth_m[cy, cx])
            return z if z > 0.0 else None

        roi = depth_m[ymin:ymax + 1, xmin:xmax + 1]
        roi_valid = roi[roi > 0.0]
        if roi_valid.size == 0:
            return None
        return float(np.median(roi_valid))

    @staticmethod
    def _quaternion_from_yaw(yaw: float) -> Quaternion:
        q = Quaternion()
        q.w = math.cos(yaw * 0.5)
        q.x = 0.0
        q.y = 0.0
        q.z = math.sin(yaw * 0.5)
        return q

    def _set_state(self, state: str) -> None:
        if self.current_state != state:
            self.current_state = state

    # ---------------------------
    # FollowHuman Action server
    # ---------------------------
    def _on_follow_goal(self, goal_request: FollowHuman.Goal) -> GoalResponse:
        # stop/disable goal always accepted
        if not goal_request.enable:
            self.get_logger().info("Stop requested via enable=False goal.")
            self._stop_following("stopped")
            return GoalResponse.ACCEPT

        # already active -> reject
        active, _ = self._get_run_snapshot()
        if active or self._follow_goal_handle is not None:
            return GoalResponse.REJECT

        return GoalResponse.ACCEPT

    def _on_follow_cancel(self, goal_handle) -> CancelResponse:
        self.get_logger().info("Cancel requested: stopping now.")
        self._stop_following("stopped")
        return CancelResponse.ACCEPT

    def _execute_follow_human(self, goal_handle) -> FollowHuman.Result:
        self._follow_goal_handle = goal_handle

        # If request is enable=False => immediate stop + invalidate
        if not goal_handle.request.enable:
            self._stop_following("stopped")
            self._follow_goal_handle = None

            result = FollowHuman.Result()
            result.success = True
            result.error_message = ""
            goal_handle.succeed()
            return result

        # Start run
        rid = self._start_new_run()
        self.last_goal_time = self.get_clock().now()
        self._set_state("following")

        try:
            while rclpy.ok() and self._run_ok(rid):
                if goal_handle.is_cancel_requested:
                    self._stop_following("stopped")
                    goal_handle.canceled()

                    result = FollowHuman.Result()
                    result.success = True
                    result.error_message = ""
                    self._follow_goal_handle = None
                    return result

                feedback = FollowHuman.Feedback()
                feedback.current_state = self.current_state
                goal_handle.publish_feedback(feedback)

                time.sleep(0.1)

        except Exception as exc:
            self._stop_following("error")

            result = FollowHuman.Result()
            result.success = False
            result.error_message = str(exc)
            goal_handle.abort()
            self._follow_goal_handle = None
            return result

        # If loop exits because run invalidated (stop called)
        self._set_state("stopped")
        if not goal_handle.is_cancel_requested:
            goal_handle.succeed()

        result = FollowHuman.Result()
        result.success = True
        result.error_message = ""
        self._follow_goal_handle = None
        return result


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HumanFollowingNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
