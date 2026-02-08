#!/home/nvidia/vision_ws/src/detection_venv/bin/python
"""
GroundedSAM2 Detection & Tracking Node for ROS2 Humble 

기능:
- Action Server로 객체 탐색 및 트래킹
- SAM2 마스크 기반 3D PointCloud 생성
- 객체: Voxel Grid + FPS로 균일한 2048개 점 생성 (토픽: /objects)
- 배경: 객체 제외 영역을 다운샘플링하여 별도 퍼블리시 (토픽: /background)
- [NEW] 배경은 항상 실시간으로 퍼블리시 (IDLE 상태에서도)
- [NEW] Detection 완료 후 저장된 PointCloud를 반복 퍼블리시
- [NEW] Action Goal의 camera_id에 따라 동적 토픽 스위칭
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from sensor_msgs.msg import Image, CompressedImage, CameraInfo, PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import String, Bool, Header
from std_srvs.srv import SetBool, Trigger
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from inha_interfaces.action import Detection
from inha_interfaces.srv import SetEnable, SavePointCloud, GetDetectionStatus, StartReplay, StopReplay
from inha_interfaces.msg import ObjectInfo
import cv2
import numpy as np
import torch
from PIL import Image as PILImage
import time
import os
import sys
import struct
import json
import threading

from rcl_interfaces.msg import SetParametersResult

# ============ 오프라인 모드 설정 ============
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# Grounded-SAM-2 패키지 경로 추가
GROUNDED_SAM2_PATH = os.path.expanduser("/home/ubuntu/vision_ws/src/Grounded-SAM-2")
if GROUNDED_SAM2_PATH not in sys.path:
    sys.path.insert(0, GROUNDED_SAM2_PATH)

# GroundingDINO (로컬 패키지)
try:
    from grounding_dino.groundingdino.util.inference import load_model as load_gdino_model, predict as gdino_predict
    import grounding_dino.groundingdino.datasets.transforms as T
    GDINO_AVAILABLE = True
except ImportError as e:
    GDINO_AVAILABLE = False
    print(f"[WARN] GroundingDINO not available: {e}")

# SAM2
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
except ImportError as e:
    SAM2_AVAILABLE = False
    print(f"[WARN] SAM2 not available: {e}")


class GroundedSAM2Node(Node):
    
    STATE_IDLE = "IDLE"
    STATE_SEARCHING = "SEARCHING"
    STATE_TRACKING = "TRACKING"
    STATE_REPLAY = "REPLAY"
    
    def __init__(self):
        super().__init__('grounded_sam2_node')
        
        self.callback_group = ReentrantCallbackGroup()
        self.service_callback_group = MutuallyExclusiveCallbackGroup()
        
        # ==================== Parameters ====================
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/aligned_depth_to_color/camera_info')
        self.declare_parameter('image_type', 'raw') 
        
        self.declare_parameter('search_timeout', 20.0)
        self.declare_parameter('box_threshold', 0.55)
        self.declare_parameter('text_threshold', 0.60)
        
        # PointCloud 파라미터
        self.declare_parameter('enable_pointcloud', True)
        self.declare_parameter('min_depth', 0.05)   # 0.1 → 0.05m로 변경
        self.declare_parameter('max_depth', 10.0)   # 2.5 → 10.0m로 변경
        self.declare_parameter('depth_scale', 0.001)
        self.declare_parameter('object_voxel_size', 0.015)
        self.declare_parameter('background_voxel_size', 0.10)
        self.declare_parameter('target_points', 2048)
        
        # [NEW] 배경 연속 퍼블리시 파라미터
        self.declare_parameter('background_always_publish', True)
        self.declare_parameter('background_publish_rate', 10.0)  # Hz
        self.declare_parameter('background_stride', 4)  # 샘플링 stride
        
        # Replay 파라미터
        self.declare_parameter('replay_rate', 1.0)  # Hz
        
        # Auto Replay 파라미터
        self.declare_parameter('auto_replay_on_success', True)
        self.declare_parameter('auto_replay_rate', 0.5)
        self.declare_parameter('auto_replay_background', True)
        
        # 모델 경로
        self.declare_parameter('gdino_config', 'grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py')
        self.declare_parameter('gdino_checkpoint', 'gdino_checkpoints/groundingdino_swint_ogc.pth')
        self.declare_parameter('sam2_config', 'configs/sam2.1/sam2.1_hiera_t.yaml')
        self.declare_parameter('sam2_checkpoint', 'checkpoints/sam2.1_hiera_tiny.pt')
        
        # 파라미터 로드
        self.image_topic = self.get_parameter('image_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.image_type = self.get_parameter('image_type').value
        self.search_timeout = self.get_parameter('search_timeout').value
        self.box_threshold = self.get_parameter('box_threshold').value
        self.text_threshold = self.get_parameter('text_threshold').value
        
        self.enable_pointcloud = self.get_parameter('enable_pointcloud').value
        self.min_depth = self.get_parameter('min_depth').value
        self.max_depth = self.get_parameter('max_depth').value
        self.depth_scale = self.get_parameter('depth_scale').value
        self.object_voxel_size = self.get_parameter('object_voxel_size').value
        self.background_voxel_size = self.get_parameter('background_voxel_size').value
        self.target_points = self.get_parameter('target_points').value
        self.replay_rate = self.get_parameter('replay_rate').value
        
        # [NEW] 배경 퍼블리시 파라미터
        self.background_always_publish = self.get_parameter('background_always_publish').value
        self.background_publish_rate = self.get_parameter('background_publish_rate').value
        self.background_stride = self.get_parameter('background_stride').value
        
        self.auto_replay_on_success = self.get_parameter('auto_replay_on_success').value
        self.auto_replay_rate = self.get_parameter('auto_replay_rate').value
        self.auto_replay_background = self.get_parameter('auto_replay_background').value
        
        self.gdino_config = os.path.join(GROUNDED_SAM2_PATH, self.get_parameter('gdino_config').value)
        self.gdino_checkpoint = os.path.join(GROUNDED_SAM2_PATH, self.get_parameter('gdino_checkpoint').value)
        self.sam2_config = self.get_parameter('sam2_config').value
        self.sam2_checkpoint = os.path.join(GROUNDED_SAM2_PATH, self.get_parameter('sam2_checkpoint').value)
        
        # ==================== Camera Configuration ====================
        self.camera_configs = {
            'head': {
                'image': '/camera/camera_head/color/image_rect_raw', 
                'depth': '/camera/camera_head/aligned_depth_to_color/image_raw',
                'info': '/camera/camera_head/aligned_depth_to_color/camera_info'
            },
            'right': {
                'image': '/camera/camera_right/color/image_rect_raw',
                'depth': '/camera/camera_right/aligned_depth_to_color/image_raw',
                'info': '/camera/camera_right/aligned_depth_to_color/camera_info'
            },
            'left': {
                'image': '/camera/camera_left/color/image_rect_raw',
                'depth': '/camera/camera_left/aligned_depth_to_color/image_raw',
                'info': '/camera/camera_left/aligned_depth_to_color/camera_info'
            },
        }
        
        self.current_camera_id = 'head'

        # ==================== State ====================
        self.state = self.STATE_IDLE
        self.text_prompt = ""
        self.search_start_time = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.action_goal_handle = None
        self.action_lock = threading.Lock()
        
        self.tracking_masks = None
        self.tracking_boxes = None
        self.tracking_labels = []
        self.tracking_scores = []
        self.current_segmentation_masks = []
        self.gdino_transform = None
        
        # Camera Data
        self.latest_rgb = None
        self.latest_rgb_header = None
        self.latest_depth = None
        self.latest_depth_header = None
        self.fx = self.fy = self.cx = self.cy = None
        self.intrinsic_width = 0
        self.intrinsic_height = 0
        self.camera_frame = None
        
        # 저장된 PointCloud 데이터
        self.saved_object_points = None
        self.saved_object_labels = None
        self.saved_background_points = None
        self.saved_background_labels = None
        self.saved_object_info = None
        self.saved_header_frame = "camera_color_optical_frame"
        
        # Replay 타이머
        self.replay_timer = None
        self.publish_background_in_replay = True
        
        # [NEW] 배경 퍼블리시 타이머
        self.background_timer = None
        
        # ==================== Publishers ====================
        self.status_pub = self.create_publisher(String, '/grounded_sam/status', 10)
        self.debug_image_pub = self.create_publisher(Image, '/grounded_sam/debug_image', 10)
        self.detection_pub = self.create_publisher(Detection2DArray, '/grounded_sam/detections', 10)
        self.object_info_pub = self.create_publisher(String, '/grounded_sam/object_info', 10)
        
        # PointCloud Publishers
        self.pointcloud_pub = self.create_publisher(PointCloud2, '/grounded_sam/pointcloud/objects', 10)
        self.background_pub = self.create_publisher(PointCloud2, '/grounded_sam/pointcloud/background', 10)
        
        # ==================== Subscribers ====================
        # 초기 구독은 head 카메라로 시작
        initial_config = self.camera_configs['head']
        self.image_topic = initial_config['image']
        self.depth_topic = initial_config['depth']
        self.camera_info_topic = initial_config['info']

        self._create_camera_subscribers(self.image_topic, self.depth_topic, self.camera_info_topic)
        
        self.search_sub = self.create_subscription(String, '/grounded_sam/search', self.search_callback, 10)
        self.stop_sub = self.create_subscription(Bool, '/grounded_sam/stop', self.stop_callback, 10)
        
        # ==================== Action Server ====================
        self._action_server = ActionServer(
            self, Detection, 'grounded_sam_detection',
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.callback_group
        )
        
        # ==================== Services ====================
        self.save_pc_srv = self.create_service(
            SavePointCloud, '/grounded_sam/save_pointcloud',
            self._save_pointcloud_callback,
            callback_group=self.service_callback_group
        )
        
        self.get_status_srv = self.create_service(
            GetDetectionStatus, '/grounded_sam/get_status',
            self._get_status_callback,
            callback_group=self.service_callback_group
        )
        
        self.start_replay_srv = self.create_service(
            StartReplay, '/grounded_sam/start_replay',
            self._start_replay_callback,
            callback_group=self.service_callback_group
        )
        
        self.stop_replay_srv = self.create_service(
            StopReplay, '/grounded_sam/stop_replay',
            self._stop_replay_srv_callback,
            callback_group=self.service_callback_group
        )
        
        self.set_enable_srv = self.create_service(
            SetEnable, '/grounded_sam/set_enable',
            self._set_enable_callback,
            callback_group=self.service_callback_group
        )
        
        self._load_models()
        self._cb_handle = self.add_on_set_parameters_callback(self.on_param_change)
        self.timeout_timer = self.create_timer(0.1, self.check_timeout)
        
        # [NEW] 배경 연속 퍼블리시 타이머 시작
        if self.background_always_publish:
            self._start_background_publisher()
        
        self._print_init_info()

    def _print_init_info(self):
        self.get_logger().info("=" * 60)
        self.get_logger().info("GroundedSAM2 Node with Continuous Background Publishing")
        self.get_logger().info(f"  Device: {self.device}")
        self.get_logger().info(f"  Background Always Publish: {self.background_always_publish}")
        self.get_logger().info(f"  Background Publish Rate: {self.background_publish_rate} Hz")
        self.get_logger().info(f"  Replay Rate: {self.replay_rate} Hz")
        self.get_logger().info("")
        self.get_logger().info("  Topics:")
        self.get_logger().info("    /grounded_sam/pointcloud/objects - 객체 PC (x,y,z)")
        self.get_logger().info("    /grounded_sam/pointcloud/background - 배경 PC (x,y,z)")
        self.get_logger().info("=" * 60)

    # ==================== Camera Subscription ====================
    def _create_camera_subscribers(self, rgb_topic, depth_topic, info_topic):
        self.get_logger().info(f"Subscribing to camera:")
        self.get_logger().info(f"  RGB: {rgb_topic}")
        self.get_logger().info(f"  Depth: {depth_topic}")
        self.get_logger().info(f"  Info: {info_topic}")
        
        # RealSense 호환 QoS
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        if self.image_type == 'raw':
            self.rgb_sub = self.create_subscription(
                Image, rgb_topic, self._image_callback, sensor_qos)
        else:
            self.rgb_sub = self.create_subscription(
                CompressedImage, rgb_topic, self._image_compressed_callback, sensor_qos)
        
        self.depth_sub = self.create_subscription(
            Image, depth_topic, self._depth_callback, sensor_qos)
        self.info_sub = self.create_subscription(
            CameraInfo, info_topic, self._camera_info_callback, sensor_qos)

    def _switch_camera(self, camera_id):
        """카메라 동적 전환"""
        target_config = self.camera_configs.get(camera_id)
        
        if target_config is None:
            self.get_logger().warn(f"Unknown camera_id '{camera_id}'. Using current configuration.")
            return

        target_image_topic = target_config['image']
        
        # 현재 토픽과 다르면 구독자 재생성
        if self.image_topic != target_image_topic:
            self.get_logger().info(f"Switching camera source to '{camera_id}'...")
            
            # 기존 구독자 제거
            if hasattr(self, 'rgb_sub') and self.rgb_sub:
                self.destroy_subscription(self.rgb_sub)
            if hasattr(self, 'depth_sub') and self.depth_sub:
                self.destroy_subscription(self.depth_sub)
            if hasattr(self, 'info_sub') and self.info_sub:
                self.destroy_subscription(self.info_sub)
            
            # 데이터 초기화
            self.latest_rgb = None
            self.latest_depth = None
            self.fx = None
            
            # 토픽 정보 업데이트
            self.image_topic = target_image_topic
            self.depth_topic = target_config['depth']
            self.camera_info_topic = target_config['info']
            self.current_camera_id = camera_id
            
            # 새 토픽으로 구독 시작
            self._create_camera_subscribers(self.image_topic, self.depth_topic, self.camera_info_topic)
            
            # 데이터 안정화 대기
            time.sleep(0.5)

    # ==================== Background Publisher ====================
    def _start_background_publisher(self):
        """배경 PointCloud 연속 퍼블리시 타이머 시작"""
        if self.background_timer is not None:
            self.background_timer.cancel()
        
        period = 1.0 / self.background_publish_rate
        self.background_timer = self.create_timer(period, self._background_publish_callback)
        self.get_logger().info(f"Background publisher started: {self.background_publish_rate} Hz")

    def _stop_background_publisher(self):
        """배경 PointCloud 연속 퍼블리시 타이머 중지"""
        if self.background_timer is not None:
            self.background_timer.cancel()
            self.background_timer = None
            self.get_logger().info("Background publisher stopped")

    def _create_pointcloud2_from_numpy(self, points: np.ndarray, header: Header) -> PointCloud2:
        """빠른 PointCloud2 생성: numpy -> raw bytes, PointField 설정 (x,y,z float32)"""
        # points: (N,3) float32
        msg = PointCloud2()
        msg.header = header
        msg.height = 1
        msg.width = 0 if points is None else int(points.shape[0])
        msg.is_dense = False
        msg.is_bigendian = False

        # fields: x,y,z float32
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 12  # 3 * 4 bytes
        msg.row_step = msg.point_step * msg.width

        if msg.width == 0:
            msg.data = b''
        else:
            # ensure float32 and C-contiguous
            arr = np.asarray(points, dtype=np.float32)
            if not arr.flags['C_CONTIGUOUS']:
                arr = np.ascontiguousarray(arr)
            msg.data = arr.tobytes()

        return msg

    def _background_publish_callback(self):
        """배경 PointCloud 생성 및 퍼블리시 (원본, 고효율 바이너리 포맷)

        성능 이슈로 SEARCHING 상태에서는 배경 퍼블리시를 일시 중지합니다.
        """
        # 우선성: 탐색 중이면 퍼블리시 중지(모델 추론 우선)
        if self.state == self.STATE_SEARCHING:
            return

        if not self.enable_pointcloud:
            return
        if self.fx is None or self.latest_depth is None:
            return

        try:
            depth_m = self.latest_depth.astype(np.float32) * self.depth_scale
            depth_H, depth_W = depth_m.shape[:2]

            # 객체 마스크 (Tracking 중이면 제외)
            if self.state == self.STATE_TRACKING and self.current_segmentation_masks:
                full_object_mask = np.zeros((depth_H, depth_W), dtype=bool)
                for mask in self.current_segmentation_masks:
                    if mask is not None:
                        if mask.shape[:2] != (depth_H, depth_W):
                            mask_resized = cv2.resize(mask.astype(np.uint8), (depth_W, depth_H),
                                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                        else:
                            mask_resized = mask.astype(bool)
                        full_object_mask = np.logical_or(full_object_mask, mask_resized)
            else:
                full_object_mask = np.zeros((depth_H, depth_W), dtype=bool)

            # 배경 마스크 (유효 depth 범위 내)
            bg_mask = np.logical_and(~full_object_mask,
                                     (depth_m > self.min_depth) & (depth_m < self.max_depth))

            # 모든 배경 픽셀 사용
            ys, xs = np.where(bg_mask)
            if len(ys) == 0:
                return

            zs = depth_m[ys, xs]

            # 카메라 내부 파라미터 스케일링
            if self.intrinsic_width > 0:
                sx = depth_W / self.intrinsic_width
                sy = depth_H / self.intrinsic_height
                fx, fy = self.fx * sx, self.fy * sy
                cx, cy = self.cx * sx, self.cy * sy
            else:
                fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy

            # 3D 좌표 계산
            px = (xs - cx) * zs / fx
            py = (ys - cy) * zs / fy
            points_3d = np.stack([px, py, zs], axis=1).astype(np.float32)

            # 저장
            self.saved_background_points = points_3d.copy()

            # 퍼블리시 (바이너리로 빠르게)
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = self.camera_frame if self.camera_frame else "camera_color_optical_frame"

            bg_msg = self._create_pointcloud2_from_numpy(points_3d, header)
            self.background_pub.publish(bg_msg)

        except Exception as e:
            self.get_logger().warn(f"Background PC Error: {e}")

    def _load_models(self):
        self.gdino_model = None
        self.sam2_predictor = None
        
        original_cwd = os.getcwd()
        os.chdir(GROUNDED_SAM2_PATH)
        try:
            if GDINO_AVAILABLE:
                self.get_logger().info("Loading GroundingDINO...")
                self.gdino_model = load_gdino_model(self.gdino_config, self.gdino_checkpoint, device=self.device)
                self.gdino_transform = T.Compose([
                    T.RandomResize([800], max_size=1333),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])
                self.get_logger().info("GroundingDINO loaded successfully")
            if SAM2_AVAILABLE:
                self.get_logger().info("Loading SAM2...")
                sam2_model = build_sam2(self.sam2_config, self.sam2_checkpoint, device=self.device)
                self.sam2_predictor = SAM2ImagePredictor(sam2_model)
                self.get_logger().info("SAM2 loaded successfully")
        except Exception as e:
            self.get_logger().error(f"Model Load Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            os.chdir(original_cwd)

    # ==================== Camera Callbacks ====================
    def _image_callback(self, msg: Image):
        try:
            cv_image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
            
            if msg.encoding == 'rgb8':
                self.latest_rgb = cv_image
            elif msg.encoding == 'bgr8':
                self.latest_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            else:
                self.latest_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            
            self.latest_rgb_header = msg.header
            
            if self.state in [self.STATE_SEARCHING, self.STATE_TRACKING]:
                self.process(self.latest_rgb, msg.header)
        except Exception as e:
            self.get_logger().warn(f"Image Error: {e}")

    def _image_compressed_callback(self, msg: CompressedImage):
        try:
            np_arr = np.frombuffer(msg.data, dtype=np.uint8)
            cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            self.latest_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            self.latest_rgb_header = msg.header
            if self.state in [self.STATE_SEARCHING, self.STATE_TRACKING]:
                self.process(self.latest_rgb, msg.header)
        except Exception as e:
            self.get_logger().warn(f"Compressed Image Error: {e}")

    def _depth_callback(self, msg: Image):
        try:
            self.latest_depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
            self.latest_depth_header = msg.header
        except Exception as e:
            self.get_logger().warn(f"Depth Error: {e}")

    def _camera_info_callback(self, msg: CameraInfo):
        if self.fx is None or self.camera_frame != msg.header.frame_id:
            K = np.array(msg.k).reshape(3, 3)
            self.fx, self.fy = K[0, 0], K[1, 1]
            self.cx, self.cy = K[0, 2], K[1, 2]
            self.camera_frame = msg.header.frame_id
            self.intrinsic_width, self.intrinsic_height = msg.width, msg.height
            self.saved_header_frame = self.camera_frame
            self.get_logger().info(f"Camera Info Updated: Frame={self.camera_frame}, Resolution={msg.width}x{msg.height}")

    # ==================== Action Callbacks ====================
    def goal_callback(self, goal_request):
        with self.action_lock:
            if self.state in [self.STATE_SEARCHING, self.STATE_TRACKING]:
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        return CancelResponse.ACCEPT

    def execute_callback(self, goal_handle):
        # Replay 중이면 중지 & 모델 다시 로드
        if self.state == self.STATE_REPLAY:
            self._stop_replay()
            self._reload_models()
        
        direction = goal_handle.request.camera_id.lower()
        target = goal_handle.request.target_object.strip()
        
        self.get_logger().info(f"Action Goal: camera_id={direction}, target={target}")
        
        # [NEW] 카메라 동적 전환
        self._switch_camera(direction)

        with self.action_lock:
            self.action_goal_handle = goal_handle
            self.text_prompt = self._preprocess_prompt(target)
            self.state = self.STATE_SEARCHING
            self.search_start_time = time.time()
            self._reset_tracking_state()
            
        feedback = Detection.Feedback()
        feedback.current_state = "SEARCHING"
        goal_handle.publish_feedback(feedback)
        
        start = time.time()
        found = False
        while time.time() - start < self.search_timeout:
            if goal_handle.is_cancel_requested:
                self._reset_state()
                goal_handle.canceled()
                return Detection.Result(success=False, error_message="Canceled")
            if self.state == self.STATE_TRACKING:
                found = True
                break
            time.sleep(0.05)
            
        result = Detection.Result()
        if found:
            self.get_logger().info(f"Object '{target}' found! Starting auto-replay...")
            result.success = True
            
            if self.auto_replay_on_success:
                time.sleep(0.1)
                
                self.replay_rate = self.auto_replay_rate
                self.publish_background_in_replay = self.auto_replay_background
                self._stop_tracking()
                self._unload_models()
                self._start_replay()
                
                feedback.current_state = "REPLAY"
                goal_handle.publish_feedback(feedback)
                self.get_logger().info(f"Auto-replay started at {self.replay_rate} Hz (models unloaded)")
            
            goal_handle.succeed()
        else:
            self.get_logger().warn(f"Object '{target}' not found (timeout)")
            result.success = False
            result.error_message = f"Object not found within {self.search_timeout}s"
            self._reset_state()
            goal_handle.abort()
        
        self.action_goal_handle = None
        return result

    # ==================== Service Callbacks ====================
    def _save_pointcloud_callback(self, request, response):
        if self.saved_object_points is None or len(self.saved_object_points) == 0:
            response.success = False
            response.message = "No pointcloud data. Run detection first."
            response.object_points = 0
            response.background_points = 0
            return response
        
        if request.save_to_file:
            import datetime
            
            save_dir = os.path.expanduser('/home/ubuntu/vision_ws/data/pointclouds')
            os.makedirs(save_dir, exist_ok=True)
            
            filename = request.filename if request.filename else f"pc_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
            filepath = os.path.join(save_dir, filename)
            
            np.savez(filepath,
                     object_points=self.saved_object_points,
                     background_points=self.saved_background_points,
                     object_info=json.dumps(self.saved_object_info),
                     frame_id=self.saved_header_frame)
            self.get_logger().info(f"PointCloud saved to {filepath}")
            response.message = f"PointCloud saved to {filepath}"
        else:
            response.message = "PointCloud in memory (not saved to file)"
        
        response.success = True
        response.object_points = len(self.saved_object_points) if self.saved_object_points is not None else 0
        response.background_points = len(self.saved_background_points) if self.saved_background_points is not None else 0
        return response

    def _get_status_callback(self, request, response):
        response.state = self.state
        response.has_saved_data = self.saved_object_points is not None and len(self.saved_object_points) > 0
        response.object_points = len(self.saved_object_points) if self.saved_object_points is not None else 0
        response.background_points = len(self.saved_background_points) if self.saved_background_points is not None else 0
        response.target_object = self.text_prompt.rstrip('.')
        response.replay_rate = float(self.replay_rate)
        return response

    def _start_replay_callback(self, request, response):
        if self.saved_object_points is None or len(self.saved_object_points) == 0:
            response.success = False
            response.message = "No saved pointcloud. Run detection first."
            return response
        
        if request.rate > 0:
            self.replay_rate = request.rate
        
        self.publish_background_in_replay = request.publish_background
        
        self._stop_tracking()
        self._unload_models()
        self._start_replay()
        
        response.success = True
        response.message = f"Replay started at {self.replay_rate} Hz (models unloaded)"
        return response

    def _stop_replay_srv_callback(self, request, response):
        if self.state != self.STATE_REPLAY:
            response.success = False
            response.message = "Not in replay mode"
            return response
        
        self._stop_replay()
        response.success = True
        response.message = "Replay stopped"
        self.get_logger().info(response.message)
        return response

    def _unload_models(self):
        self.get_logger().info("Unloading models to free GPU memory...")
        
        if self.sam2_predictor is not None:
            del self.sam2_predictor
            self.sam2_predictor = None
        
        if self.gdino_model is not None:
            del self.gdino_model
            self.gdino_model = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.get_logger().info("Models unloaded, GPU memory freed")

    def _reload_models(self):
        if self.gdino_model is None or self.sam2_predictor is None:
            self.get_logger().info("Reloading models...")
            self._load_models()

    def _set_enable_callback(self, request, response):
        if request.enable:
            self._stop_replay()
            self._reload_models()
            
            if self.background_always_publish and self.background_timer is None:
                self._start_background_publisher()
            
            response.success = True
            response.message = "Detection enabled (models reloaded)"
        else:
            self._stop_replay()
            self._reset_state()
            self._unload_models()
            
            response.success = True
            response.message = "Detection disabled (models unloaded)"
        
        self.get_logger().info(response.message)
        return response

    # ==================== Replay Logic ====================
    def _start_replay(self):
        with self.action_lock:
            self.state = self.STATE_REPLAY
        
        if self.replay_timer is not None:
            self.replay_timer.cancel()
            self.replay_timer = None
        
        period = 1.0 / self.replay_rate
        self.replay_timer = self.create_timer(period, self._replay_callback)
        self._publish_status("REPLAY_STARTED")
        self.get_logger().info(f"Replay mode started: {self.replay_rate} Hz")

    def _stop_replay(self):
        if self.replay_timer is not None:
            self.replay_timer.cancel()
            self.replay_timer = None
        
        with self.action_lock:
            if self.state == self.STATE_REPLAY:
                self.state = self.STATE_IDLE
        
        self._publish_status("REPLAY_STOPPED")

    def _stop_tracking(self):
        with self.action_lock:
            self.state = self.STATE_IDLE
            self._reset_tracking_state()

    def _replay_callback(self):
        if self.state != self.STATE_REPLAY:
            return
        
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.saved_header_frame
        
        # Object PointCloud 퍼블리시
        if self.saved_object_points is not None and len(self.saved_object_points) > 0:
            pc_msg = self._create_pointcloud2(self.saved_object_points, header)
            self.pointcloud_pub.publish(pc_msg)
            
            if self.saved_object_info:
                self.object_info_pub.publish(String(data=json.dumps(self.saved_object_info)))

    # ==================== Topic Callbacks ====================
    def search_callback(self, msg: String):
        raw = msg.data.strip()
        if not raw: return
        
        self._stop_replay()
        
        with self.action_lock:
            if self.state in [self.STATE_SEARCHING, self.STATE_TRACKING]: return
            self.text_prompt = self._preprocess_prompt(raw)
            self.state = self.STATE_SEARCHING
            self.search_start_time = time.time()
            self._reset_tracking_state()

    def stop_callback(self, msg: Bool):
        if msg.data:
            self._stop_replay()
            self._reset_state()
            self._publish_status("STOPPED")

    def check_timeout(self):
        if self.state == self.STATE_SEARCHING and self.search_start_time and not self.action_goal_handle:
            if time.time() - self.search_start_time > self.search_timeout:
                self._publish_status("NOT_FOUND")
                self._reset_state()

    def on_param_change(self, params):
        for p in params:
            if p.name == 'object_voxel_size': 
                self.object_voxel_size = p.value
            elif p.name == 'target_points': 
                self.target_points = p.value
            elif p.name == 'background_always_publish':
                self.background_always_publish = p.value
                if p.value:
                    self._start_background_publisher()
                else:
                    self._stop_background_publisher()
            elif p.name == 'background_publish_rate':
                self.background_publish_rate = p.value
                if self.background_always_publish:
                    self._start_background_publisher()
            elif p.name == 'background_stride':
                self.background_stride = p.value
            elif p.name == 'replay_rate':
                self.replay_rate = p.value
                if self.state == self.STATE_REPLAY:
                    self._start_replay()
        return SetParametersResult(successful=True)

    def _preprocess_prompt(self, text):
        t = text.lower().strip()
        return t if t.endswith(".") else t + "."

    def _reset_state(self):
        with self.action_lock:
            self.state = self.STATE_IDLE
            self.text_prompt = ""
            self.search_start_time = None
            self._reset_tracking_state()

    def _reset_tracking_state(self):
        self.tracking_masks = None
        self.tracking_boxes = None
        self.tracking_labels = []
        self.tracking_scores = []
        self.current_segmentation_masks = []

    def _publish_status(self, status):
        self.status_pub.publish(String(data=status))

    # ==================== Processing Core ====================
    def process(self, img_rgb, header):
        if self.state == self.STATE_SEARCHING:
            self._process_search(img_rgb, header)
        elif self.state == self.STATE_TRACKING:
            self._process_tracking(img_rgb, header)

    def _process_search(self, img_rgb, header):
        if not self.gdino_model or not self.text_prompt:
            return
        
        H, W = img_rgb.shape[:2]
        
        try:
            pil_img = PILImage.fromarray(img_rgb)
            img_t, _ = self.gdino_transform(pil_img, None)
            
            boxes, scores, phrases = gdino_predict(
                self.gdino_model, img_t, self.text_prompt,
                self.box_threshold, self.text_threshold, self.device
            )
            
            if len(boxes) > 0:
                boxes_scaled = boxes * torch.Tensor([W, H, W, H])
                from torchvision.ops import box_convert
                boxes_xyxy = box_convert(boxes=boxes_scaled, in_fmt="cxcywh", out_fmt="xyxy").numpy()
                scores_np = scores.numpy()
                
                self.get_logger().info(f"Found {len(boxes)} objects: {phrases}")
                
                if self.sam2_predictor:
                    self._init_tracking_with_sam2(img_rgb, boxes_xyxy, phrases, scores_np)
                else:
                    self._init_tracking_bbox_only(boxes_xyxy, phrases, scores_np)
                
                self.state = self.STATE_TRACKING
                self._publish_status("FOUND")
                self._visualize_and_publish(img_rgb.copy(), header)
            else:
                self._publish_empty_detection(img_rgb.copy(), header)
        except Exception as e:
            self.get_logger().error(f"Search Error: {e}")

    def _init_tracking_with_sam2(self, img_rgb, boxes, labels, scores):
        self.sam2_predictor.set_image(img_rgb)
        masks, _, _ = self.sam2_predictor.predict(box=boxes, multimask_output=False)
        if masks.ndim == 4: masks = masks.squeeze(1)
        elif masks.ndim == 3 and len(boxes) == 1: masks = masks[None]
        
        self.tracking_masks = masks
        self.tracking_boxes = boxes
        self.tracking_labels = list(labels)
        self.tracking_scores = scores.tolist() if hasattr(scores, 'tolist') else list(scores)

    def _init_tracking_bbox_only(self, boxes, labels, scores):
        self.tracking_masks = None
        self.tracking_boxes = boxes
        self.tracking_labels = list(labels)
        self.tracking_scores = scores.tolist() if hasattr(scores, 'tolist') else list(scores)

    def _process_tracking(self, img_rgb, header):
        if self.tracking_boxes is None or len(self.tracking_boxes) == 0:
            self._reset_state()
            self._publish_status("LOST")
            return
        
        if self.sam2_predictor and self.tracking_masks is not None:
            try:
                self.sam2_predictor.set_image(img_rgb)
                masks, _, _ = self.sam2_predictor.predict(box=self.tracking_boxes, multimask_output=False)
                if masks.ndim == 4: masks = masks.squeeze(1)
                elif masks.ndim == 3 and len(self.tracking_boxes) == 1: masks = masks[None]
                self.tracking_masks = masks
                
                new_boxes = []
                for i, mask in enumerate(masks):
                    if mask.ndim == 3: mask = mask.squeeze()
                    ys, xs = np.where(mask)
                    if len(xs) > 0: new_boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
                    elif i < len(self.tracking_boxes): new_boxes.append(self.tracking_boxes[i])
                if new_boxes: self.tracking_boxes = np.array(new_boxes)
            except Exception:
                pass
        
        self._visualize_and_publish(img_rgb.copy(), header)
        self._publish_status("TRACKING")

    def _visualize_and_publish(self, img_copy, header):
        H, W = img_copy.shape[:2]
        detections_list = []
        self.current_segmentation_masks = []
        color_palette = [(0,255,0), (255,0,0), (0,0,255), (255,255,0), (255,0,255)]
        
        if self.tracking_boxes is not None:
            for i, box in enumerate(self.tracking_boxes):
                x1, y1, x2, y2 = [int(v) for v in box]
                label = self.tracking_labels[i] if i < len(self.tracking_labels) else "obj"
                score = self.tracking_scores[i] if i < len(self.tracking_scores) else 0.0
                color = color_palette[i % len(color_palette)]
                
                mask_2d = None
                if self.tracking_masks is not None and i < len(self.tracking_masks):
                    mask = self.tracking_masks[i]
                    if mask.ndim == 3: mask = mask.squeeze()
                    if mask.shape[:2] != (H, W):
                        mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                    mask_2d = mask.astype(bool)
                    
                    if mask_2d.any():
                        overlay = np.array(color, dtype=np.uint8)
                        img_copy[mask_2d] = (img_copy[mask_2d]*0.5 + overlay*0.5).astype(np.uint8)
                        contours, _ = cv2.findContours(mask_2d.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(img_copy, contours, -1, color, 2)
                
                self.current_segmentation_masks.append(mask_2d)
                cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img_copy, f"{label} {score:.2f}", (x1, max(0, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                
                det = Detection2D()
                det.header = header
                det.bbox.center.position.x = float((x1+x2)/2)
                det.bbox.center.position.y = float((y1+y2)/2)
                det.bbox.size_x, det.bbox.size_y = float(x2-x1), float(y2-y1)
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = label
                hyp.hypothesis.score = float(score)
                det.results.append(hyp)
                detections_list.append(det)
        
        img_bgr = cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR)
        debug_msg = Image(header=header, height=H, width=W, encoding='bgr8', is_bigendian=0, step=W*3, data=img_bgr.tobytes())
        self.debug_image_pub.publish(debug_msg)
        
        det_array = Detection2DArray(header=header, detections=detections_list)
        self.detection_pub.publish(det_array)
        
        # 객체 PointCloud만 생성 (배경은 별도 타이머에서)
        if self.enable_pointcloud:
            self._generate_object_pointcloud(detections_list, header)

    def _publish_empty_detection(self, img_copy, header):
        img_bgr = cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR)
        H, W = img_bgr.shape[:2]
        debug_msg = Image(header=header, height=H, width=W, encoding='bgr8', is_bigendian=0, step=W*3, data=img_bgr.tobytes())
        self.debug_image_pub.publish(debug_msg)
        self.detection_pub.publish(Detection2DArray(header=header))

    # ==================== PointCloud Generation ====================
    def _generate_object_pointcloud(self, detections, header):
        """객체 PointCloud만 생성 (x,y,z만, label 없음)"""
        if self.fx is None or self.latest_depth is None:
            return

        try:
            depth_m = self.latest_depth.astype(np.float32) * self.depth_scale
            depth_H, depth_W = depth_m.shape[:2]
            
            all_obj_points = []
            object_info_list = []
            
            for i, det in enumerate(detections):
                if i >= len(self.current_segmentation_masks):
                    continue
                mask = self.current_segmentation_masks[i]
                if mask is None:
                    continue
                
                if mask.shape[:2] != (depth_H, depth_W):
                    mask_resized = cv2.resize(mask.astype(np.uint8), (depth_W, depth_H), 
                                              interpolation=cv2.INTER_NEAREST).astype(bool)
                else:
                    mask_resized = mask.astype(bool)
                
                points_3d = self._back_project_scaled(depth_m, mask_resized, depth_W, depth_H)
                if len(points_3d) > 0:
                    points_voxel = self._voxel_grid_downsample_numpy(points_3d, self.object_voxel_size)
                    points_fps = self._fps_sampling_numpy(points_voxel, self.target_points)
                    
                    object_id = i + 1
                    all_obj_points.append(points_fps)
                    
                    centroid = np.mean(points_fps, axis=0)
                    object_info_list.append({
                        'id': object_id,
                        'class': det.results[0].hypothesis.class_id,
                        'score': det.results[0].hypothesis.score,
                        'num_points': len(points_fps),
                        'centroid': {'x': float(centroid[0]), 'y': float(centroid[1]), 'z': float(centroid[2])}
                    })

            # Publish & Save Object PC
            pc_header = Header(stamp=self.latest_depth_header.stamp, frame_id=self.camera_frame)
            if all_obj_points:
                combined_points = np.vstack(all_obj_points)
                
                # 저장
                self.saved_object_points = combined_points.copy()
                self.saved_object_info = object_info_list.copy()
                self.saved_header_frame = self.camera_frame
                
                pc_msg = self._create_pointcloud2(combined_points, pc_header)
                self.pointcloud_pub.publish(pc_msg)
                self.object_info_pub.publish(String(data=json.dumps(object_info_list)))
                
        except Exception as e:
            self.get_logger().error(f"Object PC Gen Error: {e}")

    def _back_project_scaled(self, depth_m, mask, w, h):
        if self.intrinsic_width > 0:
            sx, sy = w / self.intrinsic_width, h / self.intrinsic_height
            fx, fy, cx, cy = self.fx*sx, self.fy*sy, self.cx*sx, self.cy*sy
        else:
            fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
            
        v, u = np.where(mask)
        if len(v) == 0: return np.zeros((0, 3))
        z = depth_m[v, u]
        valid = (z > self.min_depth) & (z < self.max_depth)
        u, v, z = u[valid], v[valid], z[valid]
        if len(z) == 0: return np.zeros((0, 3))
        
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        return np.stack([x, y, z], axis=1)

    def _voxel_grid_downsample_numpy(self, points, voxel_size):
        if len(points) == 0: return points
        voxel_indices = np.floor(points / voxel_size).astype(np.int32)
        _, unique_indices = np.unique(voxel_indices, axis=0, return_index=True)
        return points[unique_indices]

    def _fps_sampling_numpy(self, points, n_samples):
        """FPS 샘플링 - 포인트가 부족하면 복제하여 정확히 n_samples개 반환"""
        N = len(points)
        if N == 0: return np.zeros((n_samples, 3))
        
        if N < n_samples:
            repeats = (n_samples // N) + 1
            points_repeated = np.tile(points, (repeats, 1))[:n_samples]
            noise = np.random.normal(0, 0.001, points_repeated.shape)
            return points_repeated + noise
        
        PRE_SAMPLE = min(n_samples * 3, N)
        if N > PRE_SAMPLE:
            indices = np.random.choice(N, PRE_SAMPLE, replace=False)
            points = points[indices]
            N = len(points)
            
        farthest_pts = np.zeros((n_samples, 3))
        farthest_pts[0] = points[np.random.randint(N)]
        distances = np.full(N, np.inf)
        
        for i in range(1, n_samples):
            dist_sq = np.sum((points - farthest_pts[i-1])**2, axis=1)
            distances = np.minimum(distances, dist_sq)
            farthest_pts[i] = points[np.argmax(distances)]
            
        return farthest_pts

    def _create_pointcloud2(self, points, header):
        """PointCloud2 메시지 생성 (sensor_msgs_py 사용 - Octomap 호환)"""
        if len(points) == 0:
            # 빈 포인트클라우드
            return pc2.create_cloud_xyz32(header, [])
        
        # numpy array를 list of tuples로 변환
        points_list = [tuple(p) for p in points.astype(np.float32)]
        
        return pc2.create_cloud_xyz32(header, points_list)


def main(args=None):
    rclpy.init(args=args)
    node = GroundedSAM2Node()
    executor = rclpy.executors.MultiThreadedExecutor()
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