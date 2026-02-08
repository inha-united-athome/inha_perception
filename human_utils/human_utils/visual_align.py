#!/usr/bin/env python3
"""
Visual Alignment Node (Action-based)
YOLO 기반 사람 감지 후 PD 제어로 정렬 및 0.3m 전진
BT(Behavior Tree)에서 호출하기 위한 Action Server
"""

__version__ = "2.0.0"  # Action-based for BT integration
__build_date__ = "2025-01-31"

import math
import time
import threading
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Twist, PoseStamped

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed. Run: pip install ultralytics")

# Action 정의 (inha_interfaces에 추가 필요)
from inha_interfaces.action import VisualAlign


class VisualAlignNode(Node):
    def __init__(self):
        super().__init__('visual_align_node')
        
        # Parameters
        self.declare_parameter("camera_topic", "/camera/camera_head/color/image_raw/compressed")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("image_width", 640)
        self.declare_parameter("image_height", 480)
        self.declare_parameter("yolo_model", "yolov8n.pt")
        self.declare_parameter("yolo_conf_threshold", 0.5)
        self.declare_parameter("kp", 0.003)
        self.declare_parameter("kd", 0.001)
        self.declare_parameter("align_tolerance_px", 30)
        self.declare_parameter("max_angular_speed", 0.4)
        self.declare_parameter("action_name", "perception/visual_align")
        self.declare_parameter("timeout_sec", 30.0)
        
        # Load params
        self.camera_topic = self.get_parameter("camera_topic").value
        self.cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        self.image_width = self.get_parameter("image_width").value
        self.image_height = self.get_parameter("image_height").value
        self.yolo_model_path = self.get_parameter("yolo_model").value
        self.yolo_conf = self.get_parameter("yolo_conf_threshold").value
        self.kp = self.get_parameter("kp").value
        self.kd = self.get_parameter("kd").value
        self.align_tolerance = self.get_parameter("align_tolerance_px").value
        self.max_angular = self.get_parameter("max_angular_speed").value
        self.action_name = self.get_parameter("action_name").value
        self.timeout_sec = self.get_parameter("timeout_sec").value
        
        # State
        self._latest_image: Optional[CompressedImage] = None
        self._lock = threading.Lock()
        self._goal_handle = None
        
        # YOLO Model
        self._yolo = None
        if YOLO_AVAILABLE:
            try:
                self._yolo = YOLO(self.yolo_model_path)
                self.get_logger().info(f"YOLO model loaded: {self.yolo_model_path}")
            except Exception as e:
                self.get_logger().error(f"Failed to load YOLO: {e}")
        
        # Callback group
        self._cb_group = ReentrantCallbackGroup()
        
        # Subscribers
        self._sub_image = self.create_subscription(
            CompressedImage, self.camera_topic, self._on_image, 10,
            callback_group=self._cb_group
        )
        
        # Publishers
        self._pub_cmd_vel = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        
        # Action Server
        self._action_server = ActionServer(
            self, VisualAlign, self.action_name,
            execute_callback=self._execute_callback,
            goal_callback=self._goal_callback,
            cancel_callback=self._cancel_callback,
            callback_group=self._cb_group
        )
        
        self.get_logger().info(f"VisualAlignNode v{__version__} ready. Action: {self.action_name}")
    
    def _on_image(self, msg: CompressedImage):
        with self._lock:
            self._latest_image = msg
    
    def _goal_callback(self, goal_request):
        self.get_logger().info("Received visual align goal request")
        if not YOLO_AVAILABLE or not self._yolo:
            self.get_logger().error("YOLO not available, rejecting goal")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT
    
    def _cancel_callback(self, goal_handle):
        self.get_logger().info("Cancel request received")
        self._pub_cmd_vel.publish(Twist())  # Stop
        return CancelResponse.ACCEPT
    
    def _execute_callback(self, goal_handle):
        """Main action execution - alignment only"""
        self.get_logger().info("Executing visual align...")
        self._goal_handle = goal_handle
        
        result = VisualAlign.Result()
        
        # Align to person (no forward motion)
        align_success = self._do_alignment(goal_handle)
        if not align_success:
            result.success = False
            result.error_message = "Alignment failed or canceled"
            goal_handle.abort()
            return result
        
        # Success
        result.success = True
        result.error_message = ""
        goal_handle.succeed()
        return result
    
    def _do_alignment(self, goal_handle) -> bool:
        """PD control to align with detected person"""
        self.get_logger().info("Starting alignment phase...")
        
        prev_error = 0.0
        prev_time = time.time()
        start_time = time.time()
        no_detection_count = 0
        max_no_detection = 50  # 2.5초 (50 * 0.05s)
        
        while rclpy.ok():
            # Check cancel
            if goal_handle.is_cancel_requested:
                self._pub_cmd_vel.publish(Twist())
                return False
            
            # Check timeout
            if time.time() - start_time > self.timeout_sec:
                self.get_logger().warn("Alignment timeout")
                self._pub_cmd_vel.publish(Twist())
                return False
            
            # Get image
            with self._lock:
                img_msg = self._latest_image
            
            if img_msg is None:
                time.sleep(0.05)
                continue
            
            # Decode image
            try:
                np_arr = np.frombuffer(img_msg.data, np.uint8)
                cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if cv_image is None:
                    time.sleep(0.05)
                    continue
            except Exception as e:
                self.get_logger().warn(f"Image decode error: {e}")
                time.sleep(0.05)
                continue
            
            # YOLO inference
            results = self._yolo(cv_image, conf=self.yolo_conf, classes=[0], verbose=False)
            
            # Find largest person bbox
            best_box = None
            best_area = 0
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    area = (x2 - x1) * (y2 - y1)
                    if area > best_area:
                        best_area = area
                        best_box = (x1, y1, x2, y2)
            
            if best_box is None:
                no_detection_count += 1
                if no_detection_count > max_no_detection:
                    self.get_logger().warn("No person detected for too long")
                    self._pub_cmd_vel.publish(Twist())
                    return False
                self._pub_cmd_vel.publish(Twist())
                time.sleep(0.05)
                continue
            
            no_detection_count = 0
            
            # Calculate error
            x1, y1, x2, y2 = best_box
            bbox_cx = (x1 + x2) / 2
            img_cx = self.image_width / 2
            error = bbox_cx - img_cx
            
            # Check if aligned
            if abs(error) < self.align_tolerance:
                self.get_logger().info(f"Aligned! Error={error:.1f}px")
                self._pub_cmd_vel.publish(Twist())
                return True
            
            # PD Control
            current_time = time.time()
            dt = current_time - prev_time
            if dt <= 0:
                dt = 0.05
            
            d_error = (error - prev_error) / dt
            u = self.kp * error + self.kd * d_error
            
            prev_error = error
            prev_time = current_time
            
            # Apply velocity
            cmd = Twist()
            angular = -u
            if abs(angular) > self.max_angular:
                angular = math.copysign(self.max_angular, angular)
            cmd.angular.z = angular
            
            self._pub_cmd_vel.publish(cmd)
            
            # Publish feedback
            feedback = VisualAlign.Feedback()
            feedback.current_state = f"aligning (error: {error:.0f}px)"
            goal_handle.publish_feedback(feedback)
            
            time.sleep(0.05)
        
        return False
    



def main(args=None):
    rclpy.init(args=args)
    node = VisualAlignNode()
    
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
