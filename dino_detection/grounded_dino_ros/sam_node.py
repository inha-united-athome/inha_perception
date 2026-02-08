import sys
import os
import json
import struct

# =================[ 경로 설정 ]=================
GDINO_REPO_PATH = "/home/ubuntu/vision_ws/src/Grounded-SAM-2"
SAM2_CHECKPOINT = os.path.join(GDINO_REPO_PATH, "checkpoints/sam2.1_hiera_tiny.pt")
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
# ==============================================

if GDINO_REPO_PATH not in sys.path:
    sys.path.append(GDINO_REPO_PATH)

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField, CameraInfo
from vision_msgs.msg import Detection2DArray
from std_msgs.msg import String
import cv2
import torch
import numpy as np
import time

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError as e:
    print(f"Error importing SAM2: {e}")
    sys.exit(1)


def imgmsg_to_cv2(msg):
    """ROS Image 메시지를 OpenCV numpy 배열로 변환"""
    if msg.encoding == 'bgr8':
        dtype, channels = np.uint8, 3
    elif msg.encoding == 'rgb8':
        dtype, channels = np.uint8, 3
    elif msg.encoding == 'mono8':
        dtype, channels = np.uint8, 1
    elif msg.encoding == '32FC1':
        dtype, channels = np.float32, 1
    elif msg.encoding == '16UC1':
        dtype, channels = np.uint16, 1
    else:
        raise ValueError(f"Unsupported encoding: {msg.encoding}")
    
    img = np.frombuffer(msg.data, dtype=dtype)
    img = img.reshape((msg.height, msg.width, channels) if channels > 1 else (msg.height, msg.width))
    
    if msg.encoding == 'rgb8':
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def cv2_to_imgmsg(cv_image, encoding='bgr8'):
    """OpenCV numpy 배열을 ROS Image 메시지로 변환"""
    msg = Image()
    msg.height = cv_image.shape[0]
    msg.width = cv_image.shape[1]
    msg.encoding = encoding
    msg.step = msg.width * cv_image.itemsize if len(cv_image.shape) == 2 else msg.width * cv_image.shape[2] * cv_image.itemsize
    msg.data = cv_image.tobytes()
    return msg


class SAMSegmentationNode(Node):
    def __init__(self):
        super().__init__('sam_segmentation_node')

        # ==================== 파라미터 ====================
        self.declare_parameter('depth_scale', 0.001)  # mm -> m
        self.declare_parameter('process_rate', 2.0)
        self.declare_parameter('max_points', 50000)
        self.declare_parameter('min_depth', 0.1)  # 최소 depth (m)
        self.declare_parameter('max_depth', 3.0)  # 최대 depth (m)
        
        # 토픽 파라미터
        self.declare_parameter('rgb_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('depth_camera_info_topic', '/camera/camera/aligned_depth_to_color/camera_info')
        self.declare_parameter('detection_topic', '/grounded_dino/detections')
        
        self.depth_scale = self.get_parameter('depth_scale').value
        self.process_rate = self.get_parameter('process_rate').value
        self.max_points = self.get_parameter('max_points').value
        self.min_depth = self.get_parameter('min_depth').value
        self.max_depth = self.get_parameter('max_depth').value
        
        rgb_topic = self.get_parameter('rgb_topic').value
        depth_topic = self.get_parameter('depth_topic').value
        depth_camera_info_topic = self.get_parameter('depth_camera_info_topic').value
        detection_topic = self.get_parameter('detection_topic').value

        # ==================== GPU 확인 ====================
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.get_logger().info(f"=" * 50)
        self.get_logger().info(f"Using device: {self.device}")
        self.get_logger().info(f"=" * 50)
        
        # ==================== SAM2 모델 로드 ====================
        self.get_logger().info(f"Loading SAM2...")
        if not os.path.exists(SAM2_CHECKPOINT):
            self.get_logger().error(f"SAM2 checkpoint not found: {SAM2_CHECKPOINT}")
            sys.exit(1)
        
        # 작업 디렉토리 변경 (SAM2 config 로드용)
        original_cwd = os.getcwd()
        os.chdir(GDINO_REPO_PATH)
        try:
            sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=self.device)
            self.sam_predictor = SAM2ImagePredictor(sam2_model)
        finally:
            os.chdir(original_cwd)
        self.get_logger().info("SAM2 loaded!")

        # ==================== 카메라 Intrinsics ====================
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.camera_frame = None

        # ==================== 데이터 저장 ====================
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_detections = None
        self.processing = False

        # ==================== 구독자 ====================
        self.get_logger().info(f"Subscribing to:")
        self.get_logger().info(f"  RGB: {rgb_topic}")
        self.get_logger().info(f"  Depth: {depth_topic}")
        self.get_logger().info(f"  Depth CameraInfo: {depth_camera_info_topic}")
        self.get_logger().info(f"  Detection: {detection_topic}")
        
        self.sub_image = self.create_subscription(
            Image, rgb_topic, self.image_callback, 1)
        self.sub_depth = self.create_subscription(
            Image, depth_topic, self.depth_callback, 1)
        self.sub_detections = self.create_subscription(
            Detection2DArray, detection_topic, self.detection_callback, 1)
        # Depth 카메라 intrinsics 사용 (aligned_depth 기준)
        self.sub_camera_info = self.create_subscription(
            CameraInfo, depth_camera_info_topic, self.camera_info_callback, 10)

        # ==================== 발행자 ====================
        self.pub_result = self.create_publisher(Image, '/sam/result', 10)
        self.pub_mask = self.create_publisher(Image, '/sam/mask', 10)
        self.pub_pointcloud = self.create_publisher(PointCloud2, '/sam/object_points', 10)
        self.pub_object_info = self.create_publisher(String, '/sam/object_info', 10)

        # ==================== 타이머 ====================
        self.timer = self.create_timer(1.0 / self.process_rate, self.process_segmentation)

        self.get_logger().info(f"SAM Node initialized! Processing at {self.process_rate} Hz")
        self.get_logger().info(f"Depth range: {self.min_depth}m ~ {self.max_depth}m")

    def camera_info_callback(self, msg):
        """카메라 내부 파라미터 획득"""
        if self.fx is None:
            K = np.array(msg.k).reshape(3, 3)
            self.fx = K[0, 0]
            self.fy = K[1, 1]
            self.cx = K[0, 2]
            self.cy = K[1, 2]
            self.camera_frame = msg.header.frame_id
            
            self.get_logger().info(
                f"Camera intrinsics received: fx={self.fx:.1f}, fy={self.fy:.1f}, "
                f"cx={self.cx:.1f}, cy={self.cy:.1f}, frame={self.camera_frame}")

    def image_callback(self, msg):
        self.latest_rgb = msg

    def depth_callback(self, msg):
        self.latest_depth = msg

    def detection_callback(self, msg):
        self.latest_detections = msg

    def process_segmentation(self):
        """타이머 콜백 - 실제 처리"""
        if (self.latest_rgb is None or 
            self.latest_detections is None or 
            len(self.latest_detections.detections) == 0 or
            self.processing):
            return

        self.processing = True
        
        try:
            start_time = time.time()
            
            cv_image = imgmsg_to_cv2(self.latest_rgb)
            h, w = cv_image.shape[:2]
            
            # Detection에서 박스 추출
            boxes_list = []
            phrases = []
            scores_list = []
            
            for det in self.latest_detections.detections:
                cx = det.bbox.center.position.x
                cy = det.bbox.center.position.y
                bw = det.bbox.size_x
                bh = det.bbox.size_y
                
                x1 = max(0, cx - bw / 2)
                y1 = max(0, cy - bh / 2)
                x2 = min(w, cx + bw / 2)
                y2 = min(h, cy + bh / 2)
                
                # 박스 유효성 검사
                if x2 <= x1 or y2 <= y1:
                    continue
                
                boxes_list.append([x1, y1, x2, y2])
                
                if det.results:
                    phrases.append(det.results[0].hypothesis.class_id)
                    scores_list.append(det.results[0].hypothesis.score)
                else:
                    phrases.append("object")
                    scores_list.append(0.0)

            if len(boxes_list) == 0:
                self.processing = False
                return

            boxes_np = np.array(boxes_list)
            
            # SAM2 예측
            rgb_for_sam = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            
            with torch.no_grad():
                self.sam_predictor.set_image(rgb_for_sam)
                masks, sam_scores, _ = self.sam_predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=boxes_np,
                    multimask_output=False
                )

            # 마스크 shape 정리 (n, H, W)
            if masks.ndim == 4:
                masks = masks.squeeze(1)
            elif masks.ndim == 3 and len(boxes_np) == 1:
                masks = masks[np.newaxis, ...]

            # 결과 시각화
            result_image = rgb_for_sam.copy()
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
            
            # 개별 마스크 저장 (포인트클라우드 생성용)
            individual_masks = []

            for i, (mask, phrase, box) in enumerate(zip(masks, phrases, boxes_np)):
                if mask.ndim == 3:
                    mask = mask[0]
                
                mask_binary = (mask > 0.5).astype(np.uint8)
                individual_masks.append(mask_binary)
                
                # 마스크 오버레이
                color = colors[i % len(colors)]
                result_image[mask_binary > 0] = (
                    result_image[mask_binary > 0] * 0.5 + np.array(color) * 0.5
                ).astype(np.uint8)
                
                # 외곽선 그리기
                contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(result_image, contours, -1, color, 2)
                
                # 바운딩 박스와 라벨
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
                label_text = f"{phrase} {scores_list[i]:.2f}"
                cv2.putText(result_image, label_text, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 결과 발행
            result_bgr = cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR)
            out_msg = cv2_to_imgmsg(result_bgr, "bgr8")
            out_msg.header = self.latest_rgb.header
            self.pub_result.publish(out_msg)

            # Combined mask 발행
            combined_mask = np.zeros((h, w), dtype=np.uint8)
            for i, m in enumerate(individual_masks):
                combined_mask = np.maximum(combined_mask, m * (i + 1))
            
            mask_msg = cv2_to_imgmsg(combined_mask, "mono8")
            mask_msg.header = self.latest_rgb.header
            self.pub_mask.publish(mask_msg)

            # 포인트 클라우드 발행
            if self.latest_depth is not None and self.fx is not None:
                depth_image = imgmsg_to_cv2(self.latest_depth)
                self.generate_and_publish_pointcloud(
                    individual_masks, phrases, scores_list,
                    depth_image, cv_image, self.latest_rgb.header)

            elapsed = time.time() - start_time
            fps = 1.0 / elapsed if elapsed > 0 else 0
            self.get_logger().info(f"Segmented: {phrases} | {fps:.1f} FPS | {elapsed*1000:.0f}ms")

        except Exception as e:
            self.get_logger().error(f"Error: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())
        finally:
            self.processing = False

    def back_project(self, depth_m: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        역투영(Back-projection): 2D 픽셀 좌표 + depth -> 3D 카메라 좌표
        
        수식:
            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy
            Z = depth
        """
        # 마스크 영역의 픽셀 좌표 (v=row, u=col)
        v, u = np.where(mask > 0)
        
        if len(v) == 0:
            return np.array([]).reshape(0, 3)
        
        # 다운샘플링
        if len(v) > self.max_points:
            indices = np.random.choice(len(v), self.max_points, replace=False)
            v, u = v[indices], u[indices]
        
        # 해당 픽셀의 depth 값
        z = depth_m[v, u]
        
        # 유효한 depth 필터링 (min_depth ~ max_depth 범위)
        valid = (z > self.min_depth) & (z < self.max_depth)
        u = u[valid]
        v = v[valid]
        z = z[valid]
        
        if len(z) == 0:
            return np.array([]).reshape(0, 3)
        
        # 3D 좌표 계산 (핀홀 카메라 모델)
        x = (u.astype(np.float32) - self.cx) * z / self.fx
        y = (v.astype(np.float32) - self.cy) * z / self.fy
        
        points = np.stack([x, y, z], axis=1)
        
        self.get_logger().debug(
            f"Back-projection: depth range [{z.min():.3f}, {z.max():.3f}]m, "
            f"valid points: {len(z)}")
        
        return points

    def generate_and_publish_pointcloud(self, masks, labels, scores, 
                                         depth_image, rgb_image, header):
        """객체별 3D 포인트클라우드 생성 및 발행"""
        
        # Depth를 미터 단위로 변환
        depth_m = depth_image.astype(np.float32) * self.depth_scale
        H, W = depth_m.shape[:2]
        
        all_points = []
        all_colors = []
        all_labels = []
        object_info_list = []
        
        for i, (mask, label, score) in enumerate(zip(masks, labels, scores)):
            object_id = i + 1
            
            # 마스크 크기 확인 및 조정
            if mask.shape[:2] != (H, W):
                mask = cv2.resize(mask.astype(np.uint8), (W, H),
                                 interpolation=cv2.INTER_NEAREST)
            
            # 역투영으로 3D 포인트 생성
            points_3d = self.back_project(depth_m, mask)
            
            if len(points_3d) == 0:
                self.get_logger().warn(f"No valid points for object '{label}'")
                continue
            
            # 해당 픽셀들의 RGB 추출
            v, u = np.where(mask > 0)
            if len(v) > self.max_points:
                indices = np.random.choice(len(v), self.max_points, replace=False)
                v, u = v[indices], u[indices]
            
            z = depth_m[v, u]
            valid = (z > self.min_depth) & (z < self.max_depth)
            v, u = v[valid], u[valid]
            
            if len(v) > 0 and len(v) == len(points_3d):
                colors = rgb_image[v, u]  # BGR
            else:
                # 포인트 수가 맞지 않으면 기본 색상
                colors = np.full((len(points_3d), 3), 128, dtype=np.uint8)
            
            all_points.append(points_3d)
            all_colors.append(colors)
            all_labels.extend([object_id] * len(points_3d))
            
            # 객체 중심점 계산
            centroid = np.mean(points_3d, axis=0)
            
            object_info_list.append({
                'id': object_id,
                'class': label,
                'confidence': float(score),
                'num_points': len(points_3d),
                'centroid': {
                    'x': float(centroid[0]),
                    'y': float(centroid[1]),
                    'z': float(centroid[2])
                }
            })
            
            self.get_logger().info(
                f"Object '{label}': {len(points_3d)} points, "
                f"centroid: ({centroid[0]:.3f}, {centroid[1]:.3f}, {centroid[2]:.3f})m")
        
        # 포인트클라우드 발행
        if all_points:
            combined_points = np.vstack(all_points)
            combined_colors = np.vstack(all_colors)
            combined_labels = np.array(all_labels, dtype=np.int32)
            
            # PointCloud2 메시지 생성 (XYZ + RGB + Label)
            pc_msg = self.create_pointcloud2_msg(
                combined_points, combined_colors, combined_labels, header)
            self.pub_pointcloud.publish(pc_msg)
            
            # 객체 정보 퍼블리시
            info_str = json.dumps(object_info_list, indent=2)
            self.pub_object_info.publish(String(data=info_str))
            
            self.get_logger().info(
                f"Published PointCloud: {len(combined_points)} points, "
                f"{len(object_info_list)} objects")

    def create_pointcloud2_msg(self, points: np.ndarray, colors: np.ndarray,
                                labels: np.ndarray, header) -> PointCloud2:
        """
        PointCloud2 메시지 생성 (XYZ + RGB + Label)
        
        Fields:
        - x, y, z: 3D 좌표 (float32)
        - rgb: 색상 (float32로 패킹된 RGB)
        - label: 객체 ID (int32)
        """
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
            PointField(name='label', offset=16, datatype=PointField.INT32, count=1),
        ]
        
        point_step = 20  # 5 fields: 4*4 + 4 = 20 bytes
        
        # RGB 패킹 (BGR -> RGB로 변환하여 패킹)
        rgb_packed = (colors[:, 2].astype(np.uint32) << 16 |  # R
                     colors[:, 1].astype(np.uint32) << 8 |    # G
                     colors[:, 0].astype(np.uint32))          # B
        rgb_float = rgb_packed.view(np.float32)
        
        # 데이터 패킹
        data = []
        for i in range(len(points)):
            x, y, z = points[i]
            rgb = rgb_float[i]
            label = labels[i]
            data.append(struct.pack('ffffi', x, y, z, rgb, label))
        
        cloud_data = b''.join(data)
        
        pc_msg = PointCloud2()
        pc_msg.header = header
        pc_msg.header.frame_id = self.camera_frame if self.camera_frame else "camera_color_optical_frame"
        pc_msg.height = 1
        pc_msg.width = len(points)
        pc_msg.is_dense = True
        pc_msg.is_bigendian = False
        pc_msg.fields = fields
        pc_msg.point_step = point_step
        pc_msg.row_step = point_step * len(points)
        pc_msg.data = cloud_data
        
        return pc_msg


def main(args=None):
    rclpy.init(args=args)
    node = SAMSegmentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()