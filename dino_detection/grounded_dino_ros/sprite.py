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
from geometry_msgs.msg import Point
from cv_bridge import CvBridge, CvBridgeError
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

class SpriteDetectorNode(Node):
    def __init__(self):
        super().__init__('sprite_detector')
        
        self.declare_parameter('detection_prompt', 'green bottle . green plastic bottle')
        self.declare_parameter('conf_threshold', 0.35)
        self.declare_parameter('model_path', 'IDEA-Research/grounding-dino-tiny')
        
        model_id = self.get_parameter('model_path').value
        self.prompt = self.get_parameter('detection_prompt').value
        
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
            self.get_logger().info(f'Sprite Detector loaded on {self.device}')
        except Exception as e:
            self.get_logger().error(f'Model load failed: {e}')
            return

        self.bridge = CvBridge()
        self.active = False 
        
        # 🔥 첫 번째 detection 위치 저장
        self.locked_position = None  # (center_x, center_y)
        self.lock_threshold = 150    # 픽셀 거리 허용 범위
        
        self._setup_annotators()
        
        self.start_sub = self.create_subscription(Bool, '/sprite_detection/start', self.start_callback, 10)
        self.image_sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.image_callback, 10)
        self.annotated_image_pub = self.create_publisher(Image, '/sprite_detection/image', 10)
        self.detected_pub = self.create_publisher(Bool, '/sprite_detection/detected', 10)
        self.pixel_pub = self.create_publisher(Point, '/sprite_detection/pixel', 10)

    def _setup_annotators(self):
        self.COLOR_SPRITE = sv.Color(0, 200, 100)
        
        self.sprite_box_annotator = sv.RoundBoxAnnotator(
            color=self.COLOR_SPRITE,
            thickness=3,
            roundness=0.3
        )
        self.sprite_label_annotator = sv.LabelAnnotator(
            color=self.COLOR_SPRITE,
            text_color=sv.Color.WHITE,
            text_scale=0.6,
            text_thickness=2,
            text_position=sv.Position.TOP_LEFT,
            text_padding=6
        )
        self.sprite_color_annotator = sv.ColorAnnotator(
            color=self.COLOR_SPRITE,
            opacity=0.2
        )

    def start_callback(self, msg: Bool):
        self.active = msg.data
        if not self.active:
            self.locked_position = None  # 꺼지면 lock 해제
        self.get_logger().info(f'[START] Sprite Detection -> {"ACTIVE" if self.active else "PAUSED"}, Lock Reset')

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

    def _get_center(self, box):
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    def _distance(self, pos1, pos2):
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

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

            selected_box = None
            selected_score = None
            selected_label = None

            if len(boxes) > 0:
                if self.locked_position is None:
                    # 🔒 처음: 가장 오른쪽 것 선택하고 lock
                    center_x = [(box[0] + box[2]) / 2 for box in boxes]
                    rightmost_idx = np.argmax(center_x)
                    
                    selected_box = boxes[rightmost_idx]
                    selected_score = scores[rightmost_idx]
                    selected_label = labels[rightmost_idx]
                    
                    self.locked_position = self._get_center(selected_box)
                    self.get_logger().info(f'Locked position: {self.locked_position}')
                else:
                    # 🔒 Lock된 상태: 가장 가까운 것만 선택
                    min_dist = float('inf')
                    closest_idx = None
                    
                    for i, box in enumerate(boxes):
                        center = self._get_center(box)
                        dist = self._distance(center, self.locked_position)
                        if dist < min_dist and dist < self.lock_threshold:
                            min_dist = dist
                            closest_idx = i
                    
                    if closest_idx is not None:
                        selected_box = boxes[closest_idx]
                        selected_score = scores[closest_idx]
                        selected_label = labels[closest_idx]
                        # 위치 업데이트 (약간의 움직임 허용)
                        self.locked_position = self._get_center(selected_box)

            # 결과 처리
            if selected_box is not None:
                boxes = np.array([selected_box])
                scores = np.array([selected_score])
                labels = [selected_label]
                sprite_detected = True
            else:
                boxes = np.array([])
                scores = np.array([])
                labels = []
                sprite_detected = False
            
            self.publish_results(cv_image, boxes, labels, scores, msg.header)
            self.detected_pub.publish(Bool(data=sprite_detected))
            
            if sprite_detected:
                center_x, center_y = self._get_center(selected_box)
                self.pixel_pub.publish(Point(x=center_x, y=center_y, z=0.0))

        except Exception as e:
            self.get_logger().error(f"Sprite Detection Error: {e}")

    def publish_results(self, frame, boxes, labels, scores, header):
        annotated_frame = frame.copy()
        
        if len(boxes) > 0:
            sprite_detections = sv.Detections(
                xyxy=np.array(boxes),
                confidence=np.array(scores),
                class_id=np.zeros(len(boxes), dtype=int)
            )
            annotated_frame = self.sprite_color_annotator.annotate(annotated_frame, sprite_detections)
            annotated_frame = self.sprite_box_annotator.annotate(annotated_frame, sprite_detections)
            sprite_labels = [f"Sprite {scores[i]:.2f}" for i in range(len(boxes))]
            annotated_frame = self.sprite_label_annotator.annotate(annotated_frame, sprite_detections, sprite_labels)

        img_msg = self.bridge.cv2_to_imgmsg(annotated_frame, "bgr8")
        img_msg.header = header
        self.annotated_image_pub.publish(img_msg)

def main(args=None):
    rclpy.init(args=args)
    node = SpriteDetectorNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()