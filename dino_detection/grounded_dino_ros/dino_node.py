import sys
import os

GDINO_REPO_PATH = "/home/ubuntu/vision_ws/src/Grounded-SAM-2"
WEIGHTS_PATH = os.path.join(GDINO_REPO_PATH, "gdino_checkpoints/groundingdino_swint_ogc.pth")
CONFIG_PATH = os.path.join(GDINO_REPO_PATH, "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py")

if GDINO_REPO_PATH not in sys.path:
    sys.path.append(GDINO_REPO_PATH)

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
import cv2
import torch
import numpy as np
from PIL import Image as PILImage
import time

try:
    import grounding_dino.groundingdino.datasets.transforms as T
    from grounding_dino.groundingdino.util.inference import load_model, predict, annotate
except ImportError as e:
    print(f"Error importing GroundingDINO: {e}")
    sys.exit(1)


def imgmsg_to_cv2(msg):
    if msg.encoding == 'bgr8':
        dtype, channels = np.uint8, 3
    elif msg.encoding == 'rgb8':
        dtype, channels = np.uint8, 3
    else:
        raise ValueError(f"Unsupported encoding: {msg.encoding}")
    
    img = np.frombuffer(msg.data, dtype=dtype)
    img = img.reshape((msg.height, msg.width, channels))
    
    if msg.encoding == 'rgb8':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def cv2_to_imgmsg(cv_image, encoding='bgr8'):
    msg = Image()
    msg.height = cv_image.shape[0]
    msg.width = cv_image.shape[1]
    msg.encoding = encoding
    msg.step = msg.width * cv_image.shape[2]
    msg.data = cv_image.tobytes()
    return msg


class GroundedDinoNode(Node):
    def __init__(self):
        super().__init__('grounded_dino_node')

        # 파라미터
        self.declare_parameter('text_prompt', 'cup . bottle .')
        self.declare_parameter('box_threshold', 0.35)
        self.declare_parameter('text_threshold', 0.25)
        self.declare_parameter('process_rate', 5.0)
        
        self.text_prompt = self.get_parameter('text_prompt').value
        self.box_threshold = self.get_parameter('box_threshold').value
        self.text_threshold = self.get_parameter('text_threshold').value
        self.process_rate = self.get_parameter('process_rate').value

        # GPU 확인
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.get_logger().info(f"=" * 50)
        self.get_logger().info(f"CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            self.get_logger().info(f"GPU: {torch.cuda.get_device_name(0)}")
            self.get_logger().info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        self.get_logger().info(f"Using device: {self.device}")
        self.get_logger().info(f"=" * 50)

        # 모델 로드
        self.get_logger().info("Loading Grounding DINO...")
        self.model = load_model(CONFIG_PATH, WEIGHTS_PATH, device=self.device)
        self.get_logger().info("Model loaded!")

        # 전처리 transform
        self.transform = T.Compose([
            T.RandomResize([640], max_size=800),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # 프레임 제어
        self.latest_image = None
        self.processing = False

        # 구독자
        self.sub_image = self.create_subscription(
            Image, '/camera/camera/color/image_raw', self.image_callback, 1)
        
        # 발행자
        self.pub_result = self.create_publisher(Image, '/grounded_dino/result', 10)
        self.pub_detections = self.create_publisher(Detection2DArray, '/grounded_dino/detections', 10)

        # 타이머
        self.timer = self.create_timer(1.0 / self.process_rate, self.process_image)
        
        self.get_logger().info(f"Processing at {self.process_rate} Hz")

    def image_callback(self, msg):
        """이미지 저장만"""
        self.latest_image = msg

    def process_image(self):
        """타이머 콜백 - 실제 처리"""
        if self.latest_image is None or self.processing:
            return
        
        self.processing = True
        msg = self.latest_image
        
        try:
            start_time = time.time()
            
            cv_image = imgmsg_to_cv2(msg)
            h, w = cv_image.shape[:2]

            # 전처리
            pil_image = PILImage.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
            image_tensor, _ = self.transform(pil_image, None)
            image_tensor = image_tensor.to(self.device)

            # 추론
            with torch.no_grad():
                boxes, logits, phrases = predict(
                    model=self.model,
                    image=image_tensor,
                    caption=self.text_prompt,
                    box_threshold=self.box_threshold,
                    text_threshold=self.text_threshold,
                    device=self.device
                )

            # Detection2DArray 발행
            det_array = Detection2DArray()
            det_array.header = msg.header

            for box, logit, phrase in zip(boxes, logits, phrases):
                box_np = box.cpu().numpy()
                
                # Grounding DINO 출력: [cx, cy, w, h] 정규화된 값 (0~1)
                # 정규화된 좌표를 픽셀 좌표로 변환
                box_cx = box_np[0] * w
                box_cy = box_np[1] * h
                box_w = box_np[2] * w
                box_h = box_np[3] * h
                
                # x1, y1, x2, y2 계산
                x1 = box_cx - box_w / 2
                y1 = box_cy - box_h / 2
                x2 = box_cx + box_w / 2
                y2 = box_cy + box_h / 2
                
                # center와 size (절대값으로 보장)
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                bw = abs(x2 - x1)
                bh = abs(y2 - y1)
                
                det = Detection2D()
                det.bbox.center.position.x = cx
                det.bbox.center.position.y = cy
                det.bbox.size_x = bw
                det.bbox.size_y = bh
                
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = phrase
                hyp.hypothesis.score = float(logit)
                det.results.append(hyp)
                det_array.detections.append(det)

            self.pub_detections.publish(det_array)

            # 시각화
            if len(boxes) > 0:
                annotated_frame = annotate(image_source=np.array(pil_image), boxes=boxes, logits=logits, phrases=phrases)
                final_image = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
            else:
                final_image = cv_image

            out_msg = cv2_to_imgmsg(final_image, "bgr8")
            out_msg.header = msg.header
            self.pub_result.publish(out_msg)

            elapsed = time.time() - start_time
            fps = 1.0 / elapsed if elapsed > 0 else 0
            
            if len(boxes) > 0:
                self.get_logger().info(f"Detected: {phrases} | {fps:.1f} FPS | {elapsed*1000:.0f}ms")

        except Exception as e:
            self.get_logger().error(f"Error: {e}")
        finally:
            self.processing = False


def main(args=None):
    rclpy.init(args=args)
    node = GroundedDinoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()