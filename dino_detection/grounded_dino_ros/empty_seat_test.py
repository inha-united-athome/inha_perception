#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import torch
import supervision as sv
from PIL import Image as PILImage
from scipy.optimize import linear_sum_assignment
from geometry_msgs.msg import Point
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, BoundingBox2D, ObjectHypothesisWithPose
from std_msgs.msg import Bool, Int32
from cv_bridge import CvBridge, CvBridgeError
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

def iou_calculator(box1, box2):
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2
    x_left = max(x1, x1_p)
    y_top = max(y1, y1_p)
    x_right = min(x2, x2_p)
    y_bottom = min(y2, y2_p)
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2_p - x1_p) * (y2_p - y1_p)
    union_area = box1_area + box2_area - intersection_area
    return intersection_area / union_area if union_area > 0 else 0.0

def find_empty_seats(person_bboxes, chair_bboxes, iou_threshold=0.1):
    num_persons = len(person_bboxes)
    num_chairs = len(chair_bboxes)
    if num_chairs == 0: return []
    if num_persons == 0: return chair_bboxes
    
    cost_matrix = np.ones((num_persons, num_chairs), dtype=np.float32)
    for i, person_box in enumerate(person_bboxes):
        for j, chair_box in enumerate(chair_bboxes):
            iou = iou_calculator(person_box, chair_box)
            cost_matrix[i, j] = 1.0 - iou
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_chair_indices = set()
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < (1.0 - iou_threshold):
            matched_chair_indices.add(c)
    
    return [chair_bboxes[i] for i in set(range(num_chairs)) - matched_chair_indices]

class GroundingDINOSeatDetector(Node):
    def __init__(self):
        super().__init__('grounding_dino_seat')
        
        # 파라미터 설정
        self.declare_parameter('seat_prompt', 'white stool . white ottoman . white square seat')
        self.declare_parameter('person_prompt', 'sitting person . person')
        self.declare_parameter('seat_conf', 0.45)    
        self.declare_parameter('person_conf', 0.4) 
        self.declare_parameter('model_path', 'IDEA-Research/grounding-dino-tiny') 
        
        # 💡 필터링 파라미터: 면적 필터만 유지
        self.min_person_area = 5000  # 포스터 속 작은 사람 제거용
        
        model_id = self.get_parameter('model_path').value
        
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
            self.get_logger().info(f'Model loaded on {self.device}')
        except Exception as e:
            self.get_logger().error(f'Load failed: {e}')
            return

        self.bridge = CvBridge()
        self.active = False
        
        # ✨ Supervision Annotators 설정
        self._setup_annotators()
        
        self.image_sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.image_callback, 10)
        self.start_sub = self.create_subscription(Bool, '/empty_seat/start', self.start_callback, 10)
        self.annotated_image_pub = self.create_publisher(Image, '/annotated_image', 10)
        self.status_pub = self.create_publisher(Bool, '/empty_seat/status', 10)
        self.count_pub = self.create_publisher(Int32, '/empty_seat/count', 10)
        self.seat_pixel_pub = self.create_publisher(Point, '/empty_seat/seat_pixel', 10)

    def _setup_annotators(self):
        """Supervision annotators 초기화"""
        # 색상 정의
        self.COLOR_SEAT = sv.Color(0, 255, 0)        # 초록 - 모든 의자
        self.COLOR_PERSON = sv.Color(255, 165, 0)    # 주황 - 사람
        self.COLOR_EMPTY = sv.Color(255, 0, 0)       # 빨강 - 빈 의자
        
        # 의자용 (둥근 박스)
        self.seat_box_annotator = sv.RoundBoxAnnotator(
            color=self.COLOR_SEAT,
            thickness=2,
            roundness=0.3
        )
        
        # 사람용 (둥근 박스 + 라벨)
        self.person_box_annotator = sv.RoundBoxAnnotator(
            color=self.COLOR_PERSON,
            thickness=2,
            roundness=0.2
        )
        self.person_label_annotator = sv.LabelAnnotator(
            color=self.COLOR_PERSON,
            text_color=sv.Color.WHITE,
            text_scale=0.5,
            text_thickness=1,
            text_position=sv.Position.TOP_LEFT,
            text_padding=5
        )
        
        # 빈 의자용 (강조)
        self.empty_box_annotator = sv.RoundBoxAnnotator(
            color=self.COLOR_EMPTY,
            thickness=4,
            roundness=0.3
        )
        self.empty_label_annotator = sv.LabelAnnotator(
            color=self.COLOR_EMPTY,
            text_color=sv.Color.WHITE,
            text_scale=0.7,
            text_thickness=2,
            text_position=sv.Position.TOP_CENTER,
            text_padding=8
        )
        # 빈 의자 내부 채우기 (반투명)
        self.empty_color_annotator = sv.ColorAnnotator(
            color=self.COLOR_EMPTY,
            opacity=0.2
        )

    def start_callback(self, msg: Bool):
        self.active = msg.data
        self.get_logger().info(f'[START] Empty Seat Detection -> {"ACTIVE" if self.active else "PAUSED"}')

    def detect_objects(self, pil_image, text_prompt, threshold):
        inputs = self.processor(images=pil_image, text=text_prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, target_sizes=[pil_image.size[::-1]]
        )
        return results[0]["boxes"].cpu().numpy(), results[0]["scores"].cpu().numpy()

    def image_callback(self, msg: Image):
        if not self.active: return
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            pil_image = PILImage.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
            
            # 1. 의자 탐지
            seat_boxes, _ = self.detect_objects(pil_image, self.get_parameter('seat_prompt').value, self.get_parameter('seat_conf').value)
            
            # 2. 사람 탐지
            raw_person_boxes, person_scores = self.detect_objects(pil_image, self.get_parameter('person_prompt').value, self.get_parameter('person_conf').value)
            
            # 3. 💡 면적 필터링 로직
            filtered_person_boxes = []
            filtered_person_scores = []
            
            for box, score in zip(raw_person_boxes, person_scores):
                x1, y1, x2, y2 = box
                area = (x2 - x1) * (y2 - y1)
                
                if area > self.min_person_area:
                    filtered_person_boxes.append(box)
                    filtered_person_scores.append(score)
            
            # 4. 빈자리 계산
            empty_seats = find_empty_seats(filtered_person_boxes, seat_boxes)
            
            self.publish_results(cv_image, empty_seats, seat_boxes, filtered_person_boxes, filtered_person_scores, msg.header)
        except Exception as e:
            self.get_logger().error(f"Error: {e}")

    def publish_results(self, frame, empty_seats, all_seats, persons, person_scores, header):
        annotated_frame = frame.copy()
        
        # 1. 모든 의자 (초록색 둥근 박스)
        if len(all_seats) > 0:
            seat_detections = sv.Detections(
                xyxy=np.array(all_seats),
                class_id=np.zeros(len(all_seats), dtype=int)
            )
            annotated_frame = self.seat_box_annotator.annotate(annotated_frame, seat_detections)

        # 2. 필터링된 사람 (주황색 둥근 박스 + 라벨)
        if len(persons) > 0:
            person_detections = sv.Detections(
                xyxy=np.array(persons),
                confidence=np.array(person_scores),
                class_id=np.ones(len(persons), dtype=int)
            )
            annotated_frame = self.person_box_annotator.annotate(annotated_frame, person_detections)
            person_labels = [f"Person {score:.2f}" for score in person_scores]
            annotated_frame = self.person_label_annotator.annotate(annotated_frame, person_detections, person_labels)

        # 3. 빈 의자 (빨간색 강조 + 반투명 채우기 + 라벨)
        if len(empty_seats) > 0:
            empty_detections = sv.Detections(
                xyxy=np.array(empty_seats),
                class_id=np.full(len(empty_seats), 2, dtype=int)
            )
            # 반투명 채우기 먼저
            annotated_frame = self.empty_color_annotator.annotate(annotated_frame, empty_detections)
            # 둥근 박스
            annotated_frame = self.empty_box_annotator.annotate(annotated_frame, empty_detections)
            # 라벨
            empty_labels = ["EMPTY"] * len(empty_seats)
            annotated_frame = self.empty_label_annotator.annotate(annotated_frame, empty_detections, empty_labels)
            
        # Publish
        img_msg = self.bridge.cv2_to_imgmsg(annotated_frame, "bgr8")
        img_msg.header = header
        self.annotated_image_pub.publish(img_msg)
        self.status_pub.publish(Bool(data=len(empty_seats) > 0))
        self.count_pub.publish(Int32(data=len(empty_seats)))
        
        if len(empty_seats) > 0:
            p = Point(x=(empty_seats[0][0]+empty_seats[0][2])/2, y=(empty_seats[0][1]+empty_seats[0][3])/2, z=0.0)
            self.seat_pixel_pub.publish(p)

def main(args=None):
    rclpy.init(args=args)
    node = GroundingDINOSeatDetector()
    if hasattr(node, 'model'):
        rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()