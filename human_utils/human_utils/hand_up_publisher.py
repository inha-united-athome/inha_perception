#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from std_msgs.msg import Bool, Float32MultiArray
from sensor_msgs.msg import CompressedImage
from vision_msgs.msg import BoundingBox2D
from inha_interfaces.msg import ImageBbox
from inha_interfaces.action import Waving
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import threading
import time

class HandUpPublisher(Node):
    def __init__(self):
        super().__init__('hand_up_publisher_node')
        
        self.callback_group = ReentrantCallbackGroup()
        
        # 파라미터 로드
        self.declare_parameter("image_topic", "/camera/camera/color/image_raw/compressed")
        self.declare_parameter("output_topic", "/human/hand_up_image_bbox")
        self.declare_parameter("continuous_publish", True) 
        self.declare_parameter("publish_rate", 2.0)
        self.declare_parameter("waving_action_name", "perception/waving")
        self.declare_parameter("resume_topic", "/human/resume")
        
        self.image_topic = self.get_parameter("image_topic").value
        self.output_topic = self.get_parameter("output_topic").value
        self.continuous_publish = self.get_parameter("continuous_publish").value
        self.publish_rate = self.get_parameter("publish_rate").value
        self.waving_action_name = self.get_parameter("waving_action_name").value
        self.resume_topic = self.get_parameter("resume_topic").value
        
        qos_best_effort = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        
        # --- 상태 변수 ---
        self.latest_image = None
        self.latest_bbox = None
        self.hand_up_active = False   # 디텍터로부터 받은 실시간 손들기 상태
        self.hand_up_triggered = False 
        self._action_active = False    # 전체 노드 연산 스위치
        self._action_event = threading.Event()
        
        # 구독자
        self.create_subscription(Bool, "/human/hand_up_detected", self.on_hand_up, 10, callback_group=self.callback_group)
        self.create_subscription(Float32MultiArray, "/human/hand_up_bbox", self.on_bbox, 10, callback_group=self.callback_group)
        self.create_subscription(CompressedImage, self.image_topic, self.on_image, qos_best_effort, callback_group=self.callback_group)
        
        # 발행자
        self.pub_image_bbox = self.create_publisher(ImageBbox, self.output_topic, qos_best_effort)
        self.pub_resume = self.create_publisher(Bool, self.resume_topic, 10)

        # 액션 서버
        self.waving_server = ActionServer(
            self, Waving, self.waving_action_name,
            execute_callback=self._execute_waving,
            goal_callback=self._on_waving_goal,
            cancel_callback=self._on_waving_cancel,
            callback_group=self.callback_group
        )
        
        if self.continuous_publish:
            self.create_timer(1.0 / self.publish_rate, self.publish_callback, callback_group=self.callback_group)
        
        self.get_logger().info("🚀 Hand Up Publisher (Action Server) Initialized.")

    def on_image(self, msg: CompressedImage):
        if not self._action_active: return
        self.latest_image = msg
    
    def on_bbox(self, msg: Float32MultiArray):
        if not self._action_active: return
        if len(msg.data) == 4:
            self.latest_bbox = msg.data
    
    def on_hand_up(self, msg: Bool):
        """디텍터가 주는 True/False 신호에 따라 즉시 반응"""
        if not self._action_active: return
        
        if msg.data: # True: 손을 들었음
            if not self.hand_up_active:
                self.get_logger().info("✋ Detector Signal: HAND UP")
                self.hand_up_active = True
                self.publish_image_bbox()
        else: # False: 손을 내렸음
            if self.hand_up_active:
                self.get_logger().info("🚫 Detector Signal: HAND DOWN")
                self.hand_up_active = False

    def publish_callback(self):
        if self._action_active and self.hand_up_active:
            self.publish_image_bbox()
    
    def publish_image_bbox(self):
        if not self._action_active or not self.hand_up_active: 
            return
        if self.latest_image is None or self.latest_bbox is None:
            return

        try:
            image_bbox_msg = ImageBbox()
            image_bbox_msg.inha_image = self.latest_image
            x1, y1, x2, y2 = self.latest_bbox
            bbox = BoundingBox2D()
            bbox.center.position.x = (x1 + x2) / 2.0
            bbox.center.position.y = (y1 + y2) / 2.0
            bbox.size_x = float(x2 - x1)
            bbox.size_y = float(y2 - y1)
            image_bbox_msg.inha_bbox = bbox
            
            self.pub_image_bbox.publish(image_bbox_msg)

            if not self.hand_up_triggered:
                self.hand_up_triggered = True
                self._action_event.set() 
                self.get_logger().info("✅ Success: First ImageBbox sent to topic.")
        except Exception as e:
            self.get_logger().error(f"Publish error: {e}")

    def _on_waving_goal(self, goal_request: Waving.Goal):
        return GoalResponse.ACCEPT

    def _on_waving_cancel(self, goal_handle):
        self._stop_action()
        return CancelResponse.ACCEPT

    def _start_action(self):
        if not self._action_active:
            self._action_event.clear()
            self.hand_up_triggered = False
            self.hand_up_active = False
            self._action_active = True
            self.pub_resume.publish(Bool(data=True)) # 디텍터 깨우기
            self.get_logger().info("🎬 [ACTION START]")

    def _stop_action(self):
        if self._action_active:
            self._action_active = False
            self.hand_up_active = False
            self.pub_resume.publish(Bool(data=False)) # 디텍터 잠재우기
            self.get_logger().info("⏹️ [ACTION STOP]")

    def _execute_waving(self, goal_handle):
        if not goal_handle.request.start:
            self._stop_action()
            goal_handle.succeed()
            return Waving.Result(success=True)

        self._start_action()

        while rclpy.ok() and self._action_active:
            if goal_handle.is_cancel_requested:
                self._stop_action()
                goal_handle.canceled()
                return Waving.Result(success=False)

            goal_handle.publish_feedback(Waving.Feedback(current_state="waiting_for_hand_up"))

            if self._action_event.wait(timeout=0.1):
                goal_handle.succeed()
                return Waving.Result(success=True)

        return Waving.Result(success=False)

def main(args=None):
    rclpy.init(args=args)
    node = HandUpPublisher()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()