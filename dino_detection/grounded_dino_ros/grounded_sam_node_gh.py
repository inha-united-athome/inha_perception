#!/home/nvidia/vision_ws/src/detection_venv/bin/python



"""
GroundedSAM2 Detection & Tracking Node for ROS2 Humble (NumPy Optimized)

기능:
- Action Server로 객체 탐색 및 트래킹
- SAM2 마스크 기반 3D PointCloud 생성
- 객체: Voxel Grid + FPS로 균일한 2048개 점 생성 (토픽: /objects)
- 배경: 객체 제외 영역을 다운샘플링하여 별도 퍼블리시 (토픽: /background)
- [NEW] Detection 완료 후 저장된 PointCloud를 반복 퍼블리시
- [NEW] Service로 퍼블리시 중지
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from sensor_msgs.msg import Image, CompressedImage, CameraInfo, PointCloud2, PointField
from std_msgs.msg import String, Bool, Header
from std_srvs.srv import SetBool, Trigger
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from inha_interfaces.action import Detection
from inha_interfaces.srv import SetEnable, SavePointCloud, GetDetectionStatus, StartReplay, StopReplay
from inha_interfaces.msg import ObjectInfo
from tf2_ros import Buffer, TransformListener
from scipy.spatial.transform import Rotation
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
        
        # ==================== TF2 for World Frame Transform ====================
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.declare_parameter('world_frame', 'world')
        self.world_frame = self.get_parameter('world_frame').value
        
        # ==================== Parameters ====================
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/aligned_depth_to_color/camera_info')
        self.manual_intrinsics = {
            'head': {
                'width': 640, 'height': 480,
                'fx': 620.003825, 'fy': 621.879251,
                'cx': 332.901168, 'cy': 246.957157,
                'frame_id': 'camera_head_color_optical_frame'
            },
            'left': {
                'width': 848, 'height': 480,
                'fx': 434.511953, 'fy': 434.389430,
                'cx': 431.822483, 'cy': 244.910749,
                'frame_id': 'camera_left_color_optical_frame'
            },
            'right': {
                'width': 848, 'height': 480,
                'fx': 433.159669, 'fy': 433.106799,
                'cx': 423.279775, 'cy': 241.294886,
                'frame_id': 'camera_right_color_optical_frame'
            }
        }
        self.declare_parameter('image_type', 'raw') 
        
        self.declare_parameter('search_timeout', 20.0)
        self.declare_parameter('box_threshold', 0.55)
        self.declare_parameter('text_threshold', 0.60)
        
        # PointCloud 파라미터
        self.declare_parameter('enable_pointcloud', True)
        self.declare_parameter('min_depth', 0.1)
        self.declare_parameter('max_depth', 2.5)
        self.declare_parameter('depth_scale', 0.001)
        self.declare_parameter('object_voxel_size', 0.015)
        self.declare_parameter('background_voxel_size', 0.01)
        self.declare_parameter('target_points', 2048)
        
        # Replay 파라미터
        self.declare_parameter('replay_rate', 1.0)  # Hz
        
        # Auto Replay 파라미터
        self.declare_parameter('auto_replay_on_success', True)
        self.declare_parameter('auto_replay_rate', 0.5)  # 0.5 Hz (2초마다)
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
        
        self.auto_replay_on_success = self.get_parameter('auto_replay_on_success').value
        self.auto_replay_rate = self.get_parameter('auto_replay_rate').value
        self.auto_replay_background = self.get_parameter('auto_replay_background').value
        
        self.gdino_config = os.path.join(GROUNDED_SAM2_PATH, self.get_parameter('gdino_config').value)
        self.gdino_checkpoint = os.path.join(GROUNDED_SAM2_PATH, self.get_parameter('gdino_checkpoint').value)
        self.sam2_config = self.get_parameter('sam2_config').value
        self.sam2_checkpoint = os.path.join(GROUNDED_SAM2_PATH, self.get_parameter('sam2_checkpoint').value)
        
        # ==================== Camera Configuration (수정됨) ====================
        # camera_id에 따른 토픽 매핑 설정
        # 1. Front 카메라는 image_rect_raw 사용
        # 2. Left/Right는 추후 연결 시 image_rect_raw가 있다면 수정 필요
        self.camera_configs = {
            'head': {
                'image': '/camera/camera_head/color/image_raw', 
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
        
        # 현재 활성화된 카메라 ID
        self.current_camera_id = 'head'
        self._set_manual_intrinsics(self.current_camera_id)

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
        
        # ==================== Publishers ====================
        self.status_pub = self.create_publisher(String, '/grounded_sam/status', 10)
        self.debug_image_pub = self.create_publisher(Image, '/grounded_sam/debug_image', 10)
        self.detection_pub = self.create_publisher(Detection2DArray, '/grounded_sam/detections', 10)
        self.object_info_pub = self.create_publisher(String, '/grounded_sam/object_info', 10)
        
        # PointCloud Publishers
        self.pointcloud_pub = self.create_publisher(PointCloud2, '/grounded_sam/pointcloud/objects', 10)
        self.background_pub = self.create_publisher(PointCloud2, '/grounded_sam/pointcloud/background', 10)
        
        # ==================== Subscribers ====================
        # 초기 구독은 파라미터 값으로 시작 (head 설정값 사용)
        initial_config = self.camera_configs['head']
        self.image_topic = initial_config['image']
        self.depth_topic = initial_config['depth']
        #self.camera_info_topic = initial_config['info']

        self._create_camera_subscribers(self.image_topic, self.depth_topic)
        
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
        
        # ==================== Services (inha_interfaces) ====================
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
        
        self._print_init_info()

    def _print_init_info(self):
        self.get_logger().info("=" * 60)
        self.get_logger().info("GroundedSAM2 Node with PointCloud Replay")
        self.get_logger().info(f"  Device: {self.device}")
        self.get_logger().info(f"  Replay Rate: {self.replay_rate} Hz")
        self.get_logger().info("")
        self.get_logger().info("  Services:")
        self.get_logger().info("    /grounded_sam/save_and_replay (Trigger)")
        self.get_logger().info("      - Detection 후 PC 저장 & Replay 시작")
        self.get_logger().info("    /grounded_sam/stop_replay (Trigger)")
        self.get_logger().info("      - Replay 중지")
        self.get_logger().info("    /grounded_sam/replay_control (SetBool)")
        self.get_logger().info("      - true: Replay 시작, false: Replay 중지")
        self.get_logger().info("=" * 60)

    # [NEW] 카메라 구독 생성 도우미 함수
    def _set_manual_intrinsics(self, camera_id):
        """카메라 ID에 맞는 수동 Intrinsic 값을 적용"""
        params = self.manual_intrinsics.get(camera_id)
        if params:
            self.fx = params['fx']
            self.fy = params['fy']
            self.cx = params['cx']
            self.cy = params['cy']
            self.intrinsic_width = params['width']
            self.intrinsic_height = params['height']
            self.camera_frame = params['frame_id']
            self.saved_header_frame = params['frame_id']
            
            self.get_logger().info(f"Manual Intrinsics Set for '{camera_id}': "
                                   f"fx={self.fx:.2f}, fy={self.fy:.2f}, {self.intrinsic_width}x{self.intrinsic_height}")
        else:
            self.get_logger().error(f"No manual intrinsics found for camera: {camera_id}")
    
    def _create_camera_subscribers(self, rgb_topic, depth_topic): # info_topic 인자 삭제
        self.get_logger().info(f"Subscribing to camera: \n  RGB: {rgb_topic}\n  Depth: {depth_topic}\n  (Intrinsics: Manual Mode)")
        
        if self.image_type == 'raw':
            self.rgb_sub = self.create_subscription(Image, rgb_topic, self._image_callback, 10)
        else:
            self.rgb_sub = self.create_subscription(CompressedImage, rgb_topic, self._image_compressed_callback, 10)
        
        self.depth_sub = self.create_subscription(Image, depth_topic, self._depth_callback, 10)
        # self.info_sub 제거됨

    def _transform_points_to_world(self, points: np.ndarray, source_frame: str, stamp) -> np.ndarray:
        """
        PointCloud를 world 프레임으로 변환
        
        Args:
            points: (N, 3) numpy array in source_frame
            source_frame: 원본 프레임 (예: camera_head_color_optical_frame)
            stamp: 타임스탬프
            
        Returns:
            (N, 3) numpy array in world frame
        """
        if len(points) == 0:
            return points
            
        try:
            # TF lookup (최대 1초 대기)
            transform = self.tf_buffer.lookup_transform(
                self.world_frame,
                source_frame,
                stamp,
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
            
            t = transform.transform.translation
            r = transform.transform.rotation
            
            # Quaternion to rotation matrix (scipy는 xyzw 순서)
            rotation = Rotation.from_quat([r.x, r.y, r.z, r.w])
            rotation_matrix = rotation.as_matrix()
            translation = np.array([t.x, t.y, t.z])
            
            # 변환 적용: R @ p + t
            points_world = (rotation_matrix @ points.T).T + translation
            
            self.get_logger().info(f"Transformed {len(points)} points from '{source_frame}' to '{self.world_frame}'")
            return points_world
            
        except Exception as e:
            self.get_logger().error(f"TF transform failed ({source_frame} -> {self.world_frame}): {e}")
            self.get_logger().warn("Using original points without transformation")
            return points


    # [NEW] 카메라 전환 함수
    def _switch_camera(self, camera_id):
        target_config = self.camera_configs.get(camera_id)
        if target_config is None:
            self.get_logger().warn(f"Unknown camera_id '{camera_id}'. Using current configuration.")
            return

        self._set_manual_intrinsics(camera_id)
        self.current_camera_id = camera_id

        target_image_topic = target_config['image']
        
        # 2. 토픽이 다를 경우에만 구독자 재설정
        if self.image_topic != target_image_topic:
            self.get_logger().info(f"Switching camera source to '{camera_id}'...")
            
            # 기존 구독자 제거
            if self.rgb_sub: self.destroy_subscription(self.rgb_sub)
            if self.depth_sub: self.destroy_subscription(self.depth_sub)
            
            # 내부 데이터 초기화
            self.latest_rgb = None
            self.latest_depth = None
            
            # 토픽 정보 업데이트
            self.image_topic = target_image_topic
            self.depth_topic = target_config['depth']
            
            # 새 토픽으로 구독 시작
            self._create_camera_subscribers(self.image_topic, self.depth_topic)
            
            time.sleep(0.5)
        else:
            self.get_logger().info(f"Camera source is already '{camera_id}'. Intrinsics refreshed.")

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
            
            # SEARCHING 또는 TRACKING 상태에서만 처리 (REPLAY 상태에서는 처리 안함)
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

#    def _camera_info_callback(self, msg: CameraInfo):
#        # 카메라가 변경되었거나, 처음 수신하는 경우 업데이트
#        if self.fx is None or self.camera_frame != msg.header.frame_id:
#            K = np.array(msg.k).reshape(3, 3)
#            self.fx, self.fy = K[0, 0], K[1, 1]
#            self.cx, self.cy = K[0, 2], K[1, 2]
#            self.camera_frame = msg.header.frame_id
#            self.intrinsic_width, self.intrinsic_height = msg.width, msg.height
#            self.saved_header_frame = self.camera_frame
#            self.get_logger().info(f"Camera Info Updated: Frame={self.camera_frame}, Resolution={msg.width}x{msg.height}")

    # ==================== Action Callbacks ====================
    def goal_callback(self, goal_request):
        with self.action_lock:
            # REPLAY 상태에서도 새로운 Detection 요청 허용 (Replay 중지됨)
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
        
        self.get_logger().info(f"Action Goal: direction={direction}, target={target}")
        
        # [NEW] 카메라 동적 전환 (Action의 direction을 이용)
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
            
            # 자동 Replay 시작 (inference 1회 후 바로 전환)
            if self.auto_replay_on_success:
                # 잠시 대기하여 마지막 PC가 저장되도록 함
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
        """PointCloud 저장"""
        if self.saved_object_points is None or len(self.saved_object_points) == 0:
            response.success = False
            response.message = "No pointcloud data. Run detection first."
            response.object_points = 0
            response.background_points = 0
            return response
        
        # 파일로 저장 (옵션)
        if request.save_to_file:
            import datetime
            
            # [CHANGED] 저장 경로를 vision_ws/data/pointclouds/로 변경
            save_dir = os.path.expanduser('/home/ubuntu/vision_ws/data/pointclouds')
            os.makedirs(save_dir, exist_ok=True)
            
            filename = request.filename if request.filename else f"pc_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
            filepath = os.path.join(save_dir, filename)
            
            np.savez(filepath,
                     object_points=self.saved_object_points,
                     object_labels=self.saved_object_labels,
                     background_points=self.saved_background_points,
                     background_labels=self.saved_background_labels,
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
        """현재 상태 반환"""
        response.state = self.state
        response.has_saved_data = self.saved_object_points is not None and len(self.saved_object_points) > 0
        response.object_points = len(self.saved_object_points) if self.saved_object_points is not None else 0
        response.background_points = len(self.saved_background_points) if self.saved_background_points is not None else 0
        response.target_object = self.text_prompt.rstrip('.')
        response.replay_rate = float(self.replay_rate)
        return response

    def _start_replay_callback(self, request, response):
        """Replay 시작"""
        if self.saved_object_points is None or len(self.saved_object_points) == 0:
            response.success = False
            response.message = "No saved pointcloud. Run detection first."
            return response
        
        # Rate 설정
        if request.rate > 0:
            self.replay_rate = request.rate
        
        self.publish_background_in_replay = request.publish_background
        
        # Tracking 중이면 중지
        self._stop_tracking()
        
        # [NEW] 모델 언로드 (GPU 메모리 해제)
        self._unload_models()
        
        self._start_replay()
        
        response.success = True
        response.message = f"Replay started at {self.replay_rate} Hz (models unloaded)"
        return response

    def _stop_replay_srv_callback(self, request, response):
        """Replay 중지 서비스 콜백"""
        if self.state != self.STATE_REPLAY:
            response.success = False
            response.message = "Not in replay mode"
            return response
        
        self._stop_replay()
        response.success = True
        response.message = "Replay stopped"
        self.get_logger().info(response.message)
        return response

    # [NEW] 모델 언로드 함수
    def _unload_models(self):
        """GPU 메모리 해제를 위해 모델 언로드"""
        self.get_logger().info("Unloading models to free GPU memory...")
        
        # SAM2 언로드
        if self.sam2_predictor is not None:
            del self.sam2_predictor
            self.sam2_predictor = None
        
        # GroundingDINO 언로드
        if self.gdino_model is not None:
            del self.gdino_model
            self.gdino_model = None
        
        # GPU 캐시 정리
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.get_logger().info("Models unloaded, GPU memory freed")

    # [NEW] 모델 다시 로드 (필요시)
    def _reload_models(self):
        """모델 다시 로드"""
        if self.gdino_model is None or self.sam2_predictor is None:
            self.get_logger().info("Reloading models...")
            self._load_models()

    def _set_enable_callback(self, request, response):
        """Detection 활성화/비활성화"""
        if request.enable:
            # Replay 중이면 중지하고 IDLE로
            self._stop_replay()
            # [NEW] 모델 다시 로드
            self._reload_models()
            response.success = True
            response.message = "Detection enabled (models reloaded)"
        else:
            # 모든 처리 중지
            self._stop_replay()
            self._reset_state()
            # [NEW] 모델 언로드
            self._unload_models()
            response.success = True
            response.message = "Detection disabled (models unloaded)"
        
        self.get_logger().info(response.message)
        return response

    # ==================== Replay Logic ====================
    def _start_replay(self):
        """Replay 모드 시작"""
        with self.action_lock:
            self.state = self.STATE_REPLAY
        
        # 기존 타이머 제거
        if self.replay_timer is not None:
            self.replay_timer.cancel()
            self.replay_timer = None
        
        # 새 타이머 생성
        period = 1.0 / self.replay_rate
        self.replay_timer = self.create_timer(period, self._replay_callback)
        self._publish_status("REPLAY_STARTED")
        self.get_logger().info(f"Replay mode started: {self.replay_rate} Hz")

    def _stop_replay(self):
        """Replay 모드 중지"""
        if self.replay_timer is not None:
            self.replay_timer.cancel()
            self.replay_timer = None
        
        with self.action_lock:
            if self.state == self.STATE_REPLAY:
                self.state = self.STATE_IDLE
        
        self._publish_status("REPLAY_STOPPED")

    def _stop_tracking(self):
        """Tracking 중지 (Detection은 유지, Replay 전환용)"""
        with self.action_lock:
            self.state = self.STATE_IDLE
            self._reset_tracking_state()

    def _replay_callback(self):
        """저장된 PointCloud 퍼블리시 (Timer callback)"""
        if self.state != self.STATE_REPLAY:
            return
        
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.saved_header_frame
        
        # Object PointCloud 퍼블리시
        if self.saved_object_points is not None and len(self.saved_object_points) > 0:
            pc_msg = self._create_pointcloud2(
                self.saved_object_points, 
                self.saved_object_labels, 
                header
            )
            self.pointcloud_pub.publish(pc_msg)
            
            if self.saved_object_info:
                self.object_info_pub.publish(String(data=json.dumps(self.saved_object_info)))
        
        # Background PointCloud 퍼블리시 (옵션)
        if getattr(self, 'publish_background_in_replay', True):
            if self.saved_background_points is not None and len(self.saved_background_points) > 0:
                bg_msg = self._create_pointcloud2(
                    self.saved_background_points,
                    self.saved_background_labels,
                    header
                )
                self.background_pub.publish(bg_msg)

    # ==================== Topic Callbacks ====================
    def search_callback(self, msg: String):
        raw = msg.data.strip()
        if not raw: return
        
        # Replay 중이면 중지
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
            if p.name == 'object_voxel_size': self.object_voxel_size = p.value
            elif p.name == 'target_points': self.target_points = p.value
            elif p.name == 'replay_rate':
                self.replay_rate = p.value
                # Replay 중이면 타이머 재설정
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
        
        if self.enable_pointcloud:
            self._generate_and_publish_pointcloud(detections_list, header)

    def _publish_empty_detection(self, img_copy, header):
        img_bgr = cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR)
        H, W = img_bgr.shape[:2]
        debug_msg = Image(header=header, height=H, width=W, encoding='bgr8', is_bigendian=0, step=W*3, data=img_bgr.tobytes())
        self.debug_image_pub.publish(debug_msg)
        self.detection_pub.publish(Detection2DArray(header=header))


    # ==================== PointCloud Generation ====================
    def _generate_and_publish_pointcloud(self, detections, header):
        if self.fx is None or self.latest_depth is None: return

        try:
            depth_m = self.latest_depth.astype(np.float32) * self.depth_scale
            depth_H, depth_W = depth_m.shape[:2]
            
            full_object_mask = np.zeros((depth_H, depth_W), dtype=bool)
            
            all_obj_points = []
            all_obj_labels = []
            object_info_list = []
            
            # --- 1. 객체 PointCloud 생성 ---
            for i, det in enumerate(detections):
                if i >= len(self.current_segmentation_masks): continue
                mask = self.current_segmentation_masks[i]
                if mask is None: continue
                
                if mask.shape[:2] != (depth_H, depth_W):
                    mask_resized = cv2.resize(mask.astype(np.uint8), (depth_W, depth_H), interpolation=cv2.INTER_NEAREST).astype(bool)
                else:
                    mask_resized = mask.astype(bool)
                
                full_object_mask = np.logical_or(full_object_mask, mask_resized)
                
                points_3d = self._back_project_scaled(depth_m, mask_resized, depth_W, depth_H)
                
                points_voxel = self._voxel_grid_downsample_numpy(points_3d, self.object_voxel_size)
                points_clean = self._remove_outliers_numpy(points_voxel, nb_neighbors=20, std_ratio=2.0)
                if len(points_clean) > 0:
                    points_to_sample = points_clean
                else:
                    points_to_sample = points_voxel
                    
                points_fps = self._fps_sampling_numpy(points_to_sample, self.target_points)
                object_id = i + 1
                all_obj_points.append(points_fps)
                all_obj_labels.extend([object_id] * len(points_fps))
                    
                centroid = np.mean(points_fps, axis=0)
                object_info_list.append({
                    'id': object_id,
                    'class': det.results[0].hypothesis.class_id,
                    'score': det.results[0].hypothesis.score,
                    'num_points': len(points_fps),
                    'centroid': {'x': float(centroid[0]), 'y': float(centroid[1]), 'z': float(centroid[2])}
                    })

            # Publish & Save Object PC
            pc_header = Header(stamp=self.latest_depth_header.stamp, frame_id=self.world_frame)
            
            combined_points_world = None  # [NEW] 나중에 배경과 합치기 위해 저장
            
            if all_obj_points:
                combined_points = np.vstack(all_obj_points)
                combined_labels = np.array(all_obj_labels, dtype=np.int32)
                
                # World 프레임으로 변환
                combined_points_world = self._transform_points_to_world(
                    combined_points, 
                    self.camera_frame, 
                    self.latest_depth_header.stamp
                )
                
                # 저장
                self.saved_object_points = combined_points_world.copy()
                self.saved_object_labels = combined_labels.copy()
                self.saved_object_info = object_info_list.copy()
                self.saved_header_frame = self.world_frame

                # Object 토픽으로 발행 (Grasp Pose 생성용)
                pc_msg = self._create_pointcloud2(combined_points_world, combined_labels, pc_header)
                self.pointcloud_pub.publish(pc_msg)
                self.object_info_pub.publish(String(data=json.dumps(object_info_list)))
            
            # --- 2. 배경 PointCloud 생성 (객체 영역 제외) ---
            # 객체 주변 패딩으로 테두리 노이즈 제거
            kernel_size = 13
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            full_object_mask_uint8 = full_object_mask.astype(np.uint8)
            
            # 객체 영역 확장 (Dilation) -> 배경에서 제외
            dilated_mask = cv2.dilate(full_object_mask_uint8, kernel, iterations=3)
            dilated_mask_bool = dilated_mask.astype(bool)
            
            # 배경 마스크 (객체 확장 영역 제외)
            bg_mask = np.logical_and(~dilated_mask_bool, (depth_m > self.min_depth) & (depth_m < self.max_depth))

            stride = 1
            bg_y, bg_x = np.where(bg_mask[::stride, ::stride])
            bg_y *= stride
            bg_x *= stride
            
            bg_points_world = None
            
            if len(bg_y) > 0:
                bg_z = depth_m[bg_y, bg_x]
                
                if self.intrinsic_width > 0:
                    sx, sy = depth_W / self.intrinsic_width, depth_H / self.intrinsic_height
                    fx, fy, cx, cy = self.fx*sx, self.fy*sy, self.cx*sx, self.cy*sy
                else:
                    fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
                
                bg_px = (bg_x - cx) * bg_z / fx
                bg_py = (bg_y - cy) * bg_z / fy
                bg_points_3d = np.stack([bg_px, bg_py, bg_z], axis=1)
                
                # 배경 다운샘플링
                bg_voxel_size = self.background_voxel_size
                bg_points_down = self._voxel_grid_downsample_numpy(bg_points_3d, bg_voxel_size)

                bg_points_world = self._transform_points_to_world(
                    bg_points_down,
                    self.camera_frame,
                    self.latest_depth_header.stamp
                )

            # --- 3. [NEW] 배경 + 객체 합쳐서 발행 (OctoMap용) ---
            # 객체 포인트를 배경과 합쳐서 OctoMap이 장애물로 인식하도록 함
            points_for_octomap = []
            
            if bg_points_world is not None and len(bg_points_world) > 0:
                points_for_octomap.append(bg_points_world)
            
            if combined_points_world is not None and len(combined_points_world) > 0:
                # 객체 포인트도 배경에 추가 (OctoMap 장애물로 등록)
                points_for_octomap.append(combined_points_world)
            
            if points_for_octomap:
                merged_points = np.vstack(points_for_octomap)
                merged_labels = np.zeros(len(merged_points), dtype=np.int32)  # 모두 label 0 (배경)
                
                # 저장
                self.saved_background_points = merged_points.copy()
                self.saved_background_labels = merged_labels.copy()

                # Background 토픽으로 발행 (OctoMap이 구독)
                bg_msg = self._create_pointcloud2(merged_points, merged_labels, pc_header)
                self.background_pub.publish(bg_msg)
                
                self.get_logger().debug(f"Published merged PC: {len(merged_points)} points "
                                        f"(bg: {len(bg_points_world) if bg_points_world is not None else 0}, "
                                        f"obj: {len(combined_points_world) if combined_points_world is not None else 0})")
                
        except Exception as e:
            self.get_logger().error(f"PC Gen Error: {e}")
            import traceback
            traceback.print_exc()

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
    
    def _remove_outliers_numpy(self, points, nb_neighbors=30, std_ratio=1.0):
        """
        Statistical Outlier Removal (SOR) 구현
        :param nb_neighbors: 평균 거리를 구할 이웃 점의 개수 (보통 20~50)
        :param std_ratio: 표준편차 배수 (작을수록 엄격하게 제거, 보통 1.0~2.0)
        """
        if len(points) < nb_neighbors:
            return points

        try:
            from scipy.spatial import cKDTree
        except ImportError:
            self.get_logger().error("Scipy not installed. Skipping outlier removal.")
            return points

        # 1. KDTree 생성 및 이웃 탐색
        tree = cKDTree(points)
        # k=nb_neighbors+1 인 이유는 자기 자신(거리 0)이 포함되기 때문
        distances, _ = tree.query(points, k=nb_neighbors + 1)
        
        # 2. 각 점마다 이웃들까지의 평균 거리 계산 (자기 자신 제외: index 1부터)
        mean_dists = np.mean(distances[:, 1:], axis=1)

        # 3. 전체 평균과 표준편차 계산
        overall_mean = np.mean(mean_dists)
        overall_std = np.std(mean_dists)

        # 4. 임계값 설정 (평균 + N * 표준편차)
        threshold = overall_mean + (std_ratio * overall_std)

        # 5. 정상 범위 내의 점만 필터링
        filtered_points = points[mean_dists < threshold]
        
        return filtered_points

    def _fps_sampling_numpy(self, points, n_samples):
        """FPS 샘플링 - 포인트가 부족하면 복제하여 정확히 n_samples개 반환"""
        N = len(points)
        if N == 0: return np.zeros((n_samples, 3))  # 빈 배열 대신 0으로 채움
        
        # [CHANGED] 포인트가 부족하면 복제하여 n_samples개 맞춤
        if N < n_samples:
            # 기존 포인트 반복 + 약간의 노이즈 추가
            repeats = (n_samples // N) + 1
            points_repeated = np.tile(points, (repeats, 1))[:n_samples]
            # 작은 노이즈 추가 (중복 포인트 구분용)
            noise = np.random.normal(0, 0.001, points_repeated.shape)
            return points_repeated + noise
        
        # 포인트가 충분하면 FPS 수행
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

    def _create_pointcloud2(self, points, labels, header):
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        point_step = 12
        data = []
        for i in range(len(points)):
            x, y, z = points[i]
            data.append(struct.pack('fff', x, y, z))
        return PointCloud2(
            header=header, height=1, width=len(points), is_dense=True,
            is_bigendian=False, fields=fields, point_step=point_step,
            row_step=point_step*len(points), data=b''.join(data)
        )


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
