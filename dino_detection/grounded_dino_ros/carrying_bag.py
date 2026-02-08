#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import torch
import supervision as sv
from PIL import Image as PILImage
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge, CvBridgeError
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

class BagDetectorNode(Node):
    def __init__(self):
        super().__init__('bag_detector')
        
        self.declare_parameter('detection_prompt', 'bag . backpack . suitcase . handbag')
        self.declare_parameter('conf_threshold', 0.45)
        self.declare_parameter('model_path', 'IDEA-Research/grounding-dino-tiny')
        
        model_id = self.get_parameter('model_path').value
        self.prompt = self.get_parameter('detection_prompt').value
        
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
            self.get_logger().info(f'Bag Detector loaded on {self.device}')
        except Exception as e:
            self.get_logger().error(f'Model load failed: {e}')
            return

        self.bridge = CvBridge()
        self.active = False 
        
        # ✨ Supervision Annotators 설정
        self._setup_annotators()
        
        self.start_sub = self.create_subscription(Bool, '/bag_detection/start', self.start_callback, 10)
        self.image_sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.image_callback, 10)
        self.annotated_image_pub = self.create_publisher(Image, '/bag_detection/image', 10)
        self.detected_pub = self.create_publisher(Bool, '/bag_detection/detected', 10)

    def _setup_annotators(self):
        """Supervision annotators 초기화"""
        self.COLOR_BAG = sv.Color(0, 255, 255)  # 시안 - 가방
        
        self.bag_box_annotator = sv.RoundBoxAnnotator(
            color=self.COLOR_BAG,
            thickness=3,
            roundness=0.3
        )
        self.bag_label_annotator = sv.LabelAnnotator(
            color=self.COLOR_BAG,
            text_color=sv.Color.BLACK,
            text_scale=0.6,
            text_thickness=2,
            text_position=sv.Position.TOP_LEFT,
            text_padding=6
        )
        self.bag_color_annotator = sv.ColorAnnotator(
            color=self.COLOR_BAG,
            opacity=0.2
        )

    def start_callback(self, msg: Bool):
        self.active = msg.data
        self.get_logger().info(f'[START] Bag Detection state -> {"ACTIVE" if self.active else "PAUSED"}')

    def detect_objects(self, pil_image):
        inputs = self.processor(images=pil_image, text=self.prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, 
            threshold=self.get_parameter('conf_threshold').value, 
            target_sizes=[pil_image.size[::-1]]
        )
        return results[0]

    def image_callback(self, msg: Image):
        if not self.active:
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            pil_image = PILImage.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
            
            results = self.detect_objects(pil_image)
            boxes = results["boxes"].cpu().numpy()
            scores = results["scores"].cpu().numpy()
            labels = results["labels"]

            # 가방 탐지 여부
            bag_detected = len(boxes) > 0
            
            # 시각화 및 퍼블리시
            self.publish_results(cv_image, boxes, labels, scores, msg.header)
            self.detected_pub.publish(Bool(data=bag_detected))

        except Exception as e:
            self.get_logger().error(f"Bag Detection Error: {e}")

    def publish_results(self, frame, boxes, labels, scores, header):
        annotated_frame = frame.copy()
        
        if len(boxes) > 0:
            bag_detections = sv.Detections(
                xyxy=np.array(boxes),
                confidence=np.array(scores),
                class_id=np.zeros(len(boxes), dtype=int)
            )
            # 반투명 채우기
            annotated_frame = self.bag_color_annotator.annotate(annotated_frame, bag_detections)
            # 둥근 박스
            annotated_frame = self.bag_box_annotator.annotate(annotated_frame, bag_detections)
            # 라벨
            bag_labels = [f" {labels[i]} {scores[i]:.2f}" for i in range(len(boxes))]
            annotated_frame = self.bag_label_annotator.annotate(annotated_frame, bag_detections, bag_labels)

        img_msg = self.bridge.cv2_to_imgmsg(annotated_frame, "bgr8")
        img_msg.header = header
        self.annotated_image_pub.publish(img_msg)

def main(args=None):
    rclpy.init(args=args)
    node = BagDetectorNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()