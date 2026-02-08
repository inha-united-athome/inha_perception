#!/usr/bin/env python3
"""
라이다+YOLO 기반 사람 인식에서 손든 사람의 3차원 좌표를 기반으로
최적의 접근 포즈를 샘플링하는 노드 (Cost-based Optimization)
"""

__version__ = "5.1.2"  # pre align시 액션 동기화 문제 해결 
__build_date__ = "2025-02-02 20:24"

import math
from typing import List, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.action import ActionServer, ActionClient, CancelResponse, GoalResponse
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Quaternion, Twist
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.duration import Duration
from std_msgs.msg import Bool
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus
from inha_interfaces.action import WavingApproach
import tf2_ros
import threading
import time


class HandUpPoseSampler(Node):
    def __init__(self):
        super().__init__('hand_up_pose_sampler_node')

        # Parameters (거리를 0.8m ~ 1.2m로 하향 조정)
        self.declare_parameter("input_pose_topic", "/human/hand_up_goal")
        self.declare_parameter("output_pose_topic", "/human/approach_pose")
        self.declare_parameter("candidates_topic", "/human/approach_pose_candidates")
        self.declare_parameter("costmap_topic", "/local_costmap/costmap")
        self.declare_parameter("global_costmap_topic", "/global_costmap/costmap")  # Global costmap
        self.declare_parameter("enable_topic", "/human/pose_sampling_enable")
        self.declare_parameter("publish_candidates", True)
        self.declare_parameter("publish_candidate_markers", False)
        self.declare_parameter("publish_goal_marker", True)
        self.declare_parameter("base_frame", "laser_frame")
        self.declare_parameter("radii", [1.2, 1.4, 1.6])
        self.declare_parameter("angle_step_deg", 5.0)
        self.declare_parameter("wedge_half_angle_deg", 80.0)
        self.declare_parameter("occupied_threshold", 50)  # 장애물 판정 임계값 (낮추면 더 엄격)
        self.declare_parameter("inflation_threshold", 20)  # 이 이상이면 팔요
        self.declare_parameter("unknown_is_obstacle", False)  # Exploration 시 False 권장
        self.declare_parameter("unknown_cost", 20)  # Unknown 영역의 cost (0-99, 낮을수록 선호)
        self.declare_parameter("footprint_radius", 0.3)
        self.declare_parameter("cost_weight", 50.0) # 점수 계산 시 코스트 가중치
        self.declare_parameter("wave_approach_action_name", "perception/waving_approach")
        self.declare_parameter("action_timeout_sec", 0.0)
        self.declare_parameter("nav_action_name", "/navigate_to_pose")
        self.declare_parameter("send_nav_goal", True)
        # Continuous Replanning Parameters (Waypoint 대신 실시간 goal 업데이트)
        self.declare_parameter("goal_update_interval_sec", 2.0)  # goal 리샘플링 주기
        self.declare_parameter("goal_lock_distance", 0.8)  # 이 거리 이내면 goal 업데이트 중단
        self.declare_parameter("replanning_timeout_sec", 15.0)  # stuck 판단 시간
        self.declare_parameter("max_replanning_attempts", 3)  # 최대 재계획 횟수
        self.declare_parameter("candidates_marker_topic", "/human/approach_pose_candidates_markers")
        self.declare_parameter("goal_marker_topic", "/human/hand_up_goal_marker")
        self.declare_parameter("candidate_marker_scale", [0.25, 0.05, 0.05])
        self.declare_parameter("goal_marker_scale", 0.25)
        self.declare_parameter("candidate_marker_color", [0.15, 0.85, 0.25, 0.9])
        self.declare_parameter("goal_marker_color", [1.0, 0.35, 0.1, 0.9])
        self.declare_parameter("marker_lifetime_sec", 0.0)

        # Load values
        self.input_pose_topic = self.get_parameter("input_pose_topic").value
        self.output_pose_topic = self.get_parameter("output_pose_topic").value
        self.candidates_topic = self.get_parameter("candidates_topic").value
        self.costmap_topic = self.get_parameter("costmap_topic").value
        self.global_costmap_topic = self.get_parameter("global_costmap_topic").value
        self.enable_topic = self.get_parameter("enable_topic").value
        self.publish_candidates = self.get_parameter("publish_candidates").value
        self.publish_candidate_markers = self.get_parameter("publish_candidate_markers").value
        self.publish_goal_marker = self.get_parameter("publish_goal_marker").value
        self.base_frame = self.get_parameter("base_frame").value
        self.radii = [float(r) for r in self.get_parameter("radii").value]
        self.angle_step_deg = float(self.get_parameter("angle_step_deg").value)
        self.wedge_half_angle_deg = float(self.get_parameter("wedge_half_angle_deg").value)
        self.occupied_threshold = int(self.get_parameter("occupied_threshold").value)
        self.inflation_threshold = int(self.get_parameter("inflation_threshold").value)
        self.unknown_is_obstacle = bool(self.get_parameter("unknown_is_obstacle").value)
        self.unknown_cost = int(self.get_parameter("unknown_cost").value)
        self.footprint_radius = float(self.get_parameter("footprint_radius").value)
        self.cost_weight = float(self.get_parameter("cost_weight").value)
        self.wave_approach_action_name = self.get_parameter("wave_approach_action_name").value
        self.action_timeout_sec = float(self.get_parameter("action_timeout_sec").value)
        self.nav_action_name = self.get_parameter("nav_action_name").value
        self.send_nav_goal = bool(self.get_parameter("send_nav_goal").value)
        self.goal_update_interval_sec = float(self.get_parameter("goal_update_interval_sec").value)
        self.goal_lock_distance = float(self.get_parameter("goal_lock_distance").value)
        self.replanning_timeout_sec = float(self.get_parameter("replanning_timeout_sec").value)
        self.max_replanning_attempts = int(self.get_parameter("max_replanning_attempts").value)
        self.candidates_marker_topic = self.get_parameter("candidates_marker_topic").value
        self.goal_marker_topic = self.get_parameter("goal_marker_topic").value
        self.candidate_marker_scale = self._parse_vec3(self.get_parameter("candidate_marker_scale").value, [0.25, 0.05, 0.05])
        self.goal_marker_scale = float(self.get_parameter("goal_marker_scale").value)
        self.candidate_marker_color = self._parse_vec4(self.get_parameter("candidate_marker_color").value, [0.15, 0.85, 0.25, 0.9])
        self.goal_marker_color = self._parse_vec4(self.get_parameter("goal_marker_color").value, [1.0, 0.35, 0.1, 0.9])
        self.marker_lifetime_sec = float(self.get_parameter("marker_lifetime_sec").value)

        # State
        self.costmap: Optional[OccupancyGrid] = None
        self.global_costmap: Optional[OccupancyGrid] = None  # Global costmap
        self.sampling_enabled = False
        self._action_active = False
        self._action_goal_handle = None
        self._action_event = threading.Event()
        self._action_lock = threading.Lock()
        self._action_result_pose: Optional[PoseStamped] = None
        self._latest_target_pose: Optional[PoseStamped] = None
        self._nav_goal_handle = None
        self._nav_result_event = threading.Event()
        self._nav_result_status = None
        self._nav_error = ""
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self._last_candidate_marker_count = 0
        # Continuous Replanning State
        self._current_goal: Optional[PoseStamped] = None
        self._goal_locked = False  # True면 goal 업데이트 중단
        self._replanning_count = 0
        self._last_progress_time = 0.0
        self._last_robot_position: Optional[Tuple[float, float]] = None
        self._nav_in_progress = False
        self._stuck_check_distance = 0.3
        self._last_goal_update_time = 0.0

        # Subscribers
        self.sub_target = self.create_subscription(PoseStamped, self.input_pose_topic, self.on_target_pose, 10)
        self.sub_costmap = self.create_subscription(OccupancyGrid, self.costmap_topic, self.on_costmap, 10)
        self.sub_global_costmap = self.create_subscription(OccupancyGrid, self.global_costmap_topic, self.on_global_costmap, 10)
        self.sub_enable = self.create_subscription(Bool, self.enable_topic, self.on_enable, 10)

        # Publishers
        self.pub_pose = self.create_publisher(PoseStamped, self.output_pose_topic, 10)
        self.pub_candidates = self.create_publisher(PoseArray, self.candidates_topic, 10)
        self.pub_candidate_markers = self.create_publisher(MarkerArray, self.candidates_marker_topic, 10)
        self.pub_goal_marker = self.create_publisher(Marker, self.goal_marker_topic, 10)
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.nav_client = ActionClient(self, NavigateToPose, self.nav_action_name)
        
        # Visual Align은 BT에서 별도 Action으로 호출 (이 노드에서는 호출하지 않음)
        
        self._final_rotation_active = False
        self._pending_rotation_start = False
        self._final_forward_active = False
        self._final_rotation_finished_event = threading.Event()
        self._rotation_timer = None
        self._forward_timer = None
        self._forward_start_pos = None
        
        self.wave_approach_server = ActionServer(
            self, WavingApproach, self.wave_approach_action_name,
            execute_callback=self._execute_wave_approach,
            goal_callback=self._on_wave_approach_goal,
            cancel_callback=self._on_wave_approach_cancel,
        )

        self.get_logger().info(f"========================================")
        self.get_logger().info(f"HandUpPoseSampler v{__version__} ({__build_date__})")
        self.get_logger().info(f"========================================")
        self.get_logger().info("Node initialized with waypoint navigation + replanning")

    # --- Callbacks ---
    def on_costmap(self, msg: OccupancyGrid):
        self.costmap = msg

    def on_global_costmap(self, msg: OccupancyGrid):
        self.global_costmap = msg

    def on_enable(self, msg: Bool):
        self.sampling_enabled = bool(msg.data)

    def on_target_pose(self, msg: PoseStamped):
        self._latest_target_pose = msg
        self._publish_goal_marker(msg)
        if self.sampling_enabled and self.costmap:
            self._sample_and_publish(msg)

    # --- Core Logic ---
    def _sample_and_publish(self, msg: PoseStamped) -> None:
        self._latest_target_pose = msg
        
        # 최적 approach pose와 모든 후보 찾기
        best_pose, candidates = self._find_best_approach_pose()
        
        # Candidates publish & markers
        if candidates and self.costmap:
            costmap_frame = self.costmap.header.frame_id or msg.header.frame_id
            header = PoseStamped().header
            header.frame_id = costmap_frame
            header.stamp = self.get_clock().now().to_msg()
            
            if self.publish_candidates:
                cand_msg = PoseArray(header=header)
                cand_msg.poses = candidates
                self.pub_candidates.publish(cand_msg)
            if self.publish_candidate_markers:
                self._publish_candidate_markers(header, candidates)

        # 결과 처리
        if best_pose:
            self.pub_pose.publish(best_pose)
            
            self.get_logger().info(
                f"Chosen Pose: x={best_pose.pose.position.x:.2f}, y={best_pose.pose.position.y:.2f}"
            )
            
            # Goal marker publish
            self._publish_goal_marker(best_pose)

            if self.send_nav_goal:
                self._current_goal = best_pose
                self._goal_locked = False
                self._replanning_count = 0
                self._last_goal_update_time = time.time()
                self._send_nav_goal(best_pose)
                self._start_continuous_replanning(best_pose.header.frame_id)
            self._notify_action_success(best_pose)
        else:
            self.get_logger().warn("Failed to find any safe approach pose")
            if self.costmap:
                 self._clear_candidate_markers(self.costmap.header.frame_id or msg.header.frame_id)

    def _evaluate_pose(self, x: float, y: float, frame_id: str) -> Tuple[bool, float]:
        """
        포즈의 유효성 여부와 주변 코스트 평균을 반환
        Global costmap에서 장애물이면 거부, Local costmap은 점수 계산용
        """
        # 1. Global costmap에서 장애물 체크 (정적 장애물) - frame_id 전달
        if not self._check_global_costmap(x, y, frame_id):
            return False, 100.0
        
        # 2. Local costmap에서 점수 계산
        if self.costmap is None: return False, 100.0
        
        info = self.costmap.info
        res = info.resolution
        
        # Local Costmap으로 좌표 변환 (만약 다르다면)
        costmap_frame = self.costmap.header.frame_id
        if frame_id != costmap_frame:
            c_pt = self._transform_point(x, y, frame_id, costmap_frame)
            if c_pt is None: return False, 100.0
            cx_check, cy_check = c_pt
        else:
            cx_check, cy_check = x, y
            
        mx = int((cx_check - info.origin.position.x) / res)
        my = int((cy_check - info.origin.position.y) / res)

        # Costmap 범위 밖이면 unknown으로 취급 (exploration 중일 수 있음)
        if mx < 0 or my < 0 or mx >= info.width or my >= info.height:
            if self.unknown_is_obstacle:
                return False, 100.0
            else:
                return True, float(self.unknown_cost)

        # 풋프린트 반경 내 셀 검사
        radius_cells = int(math.ceil(self.footprint_radius / res))
        total_cost = 0
        count = 0
        unknown_count = 0

        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                if dx*dx + dy*dy > radius_cells*radius_cells: continue
                cx, cy = mx + dx, my + dy
                
                if cx < 0 or cy < 0 or cx >= info.width or cy >= info.height:
                    if self.unknown_is_obstacle:
                        return False, 100.0
                    unknown_count += 1
                    total_cost += self.unknown_cost
                    count += 1
                    continue
                
                cost = self.costmap.data[cx + cy * info.width]
                
                # Unknown 처리 (-1 또는 255)
                if cost < 0 or cost == 255:
                    if self.unknown_is_obstacle:
                        return False, 100.0
                    unknown_count += 1
                    cost = self.unknown_cost
                # Local에서는 높은 cost도 허용 (사람일 수 있음), 점수에만 반영
                
                total_cost += cost
                count += 1
        
        avg_cost = total_cost / count if count > 0 else 0.0
        return True, avg_cost

    def _check_global_costmap(self, x: float, y: float, input_frame: str) -> bool:
        """Global costmap에서 장애물 여부 체크 (정적 장애물만)"""
        if self.global_costmap is None:
            return True  # global costmap 없으면 통과
            
        global_frame = self.global_costmap.header.frame_id
        
        # 좌표 변환 (input_frame -> global_frame)
        if input_frame != global_frame:
            pt = self._transform_point(x, y, input_frame, global_frame)
            if pt is None:
                return True  # 변환 실패시 안전하게 통과 (또는 보수적으로 reject)
            gx, gy = pt
        else:
            gx, gy = x, y
        
        info = self.global_costmap.info
        res = info.resolution
        mx = int((gx - info.origin.position.x) / res)
        my = int((gy - info.origin.position.y) / res)
        
        # 범위 밖이면 통과
        if mx < 0 or my < 0 or mx >= info.width or my >= info.height:
            return True
        
        # 풋프린트 체크
        radius_cells = int(math.ceil(self.footprint_radius / res))
        
        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                if dx*dx + dy*dy > radius_cells*radius_cells: continue
                cx, cy = mx + dx, my + dy
                
                if cx < 0 or cy < 0 or cx >= info.width or cy >= info.height:
                    continue  # 범위 밖은 무시
                
                cost = self.global_costmap.data[cx + cy * info.width]
                
                # Global에서 occupied면 거부 (정적 장애물)
                # Inflation 영역은 Local Planner가 회피하도록 허용 (전역 경로 계획 방해 방지)
                if cost >= self.occupied_threshold:
                    return False
        
        return True

    # --- Helpers (Angles, Quaternions) ---
    def _get_robot_xy(self, target_frame: str) -> Optional[Tuple[float, float]]:
        if not target_frame:
            return None
        try:
            tf = self._tf_buffer.lookup_transform(
                target_frame, self.base_frame, Time()
            )
            return (tf.transform.translation.x, tf.transform.translation.y)
        except Exception as e:
            self.get_logger().warn(f"TF lookup failed: {e}")
            return None

    def _transform_point(self, x: float, y: float, from_frame: str, to_frame: str) -> Optional[Tuple[float, float]]:
        """좌표 변환"""
        if from_frame == to_frame:
            return x, y
        try:
            # 0.1초 타임아웃으로 안정성 확보
            tf = self._tf_buffer.lookup_transform(
                to_frame, from_frame, Time(), timeout=Duration(seconds=0.1)
            )
            # Point 변환
            from geometry_msgs.msg import PointStamped
            pt = PointStamped()
            pt.header.frame_id = from_frame
            pt.point.x = x
            pt.point.y = y
            pt.point.z = 0.0
            
            import tf2_geometry_msgs
            out_pt = tf2_geometry_msgs.do_transform_point(pt, tf)
            return out_pt.point.x, out_pt.point.y
        except Exception as e:
            self.get_logger().warn(f"Point transform failed ({from_frame}->{to_frame}): {e}")
            return None

    @staticmethod
    def _distance_to_robot(robot_xy: Optional[Tuple[float, float]], pose: Pose) -> float:
        if robot_xy is None:
            return float("inf")
        dx = pose.position.x - robot_xy[0]
        dy = pose.position.y - robot_xy[1]
        return math.hypot(dx, dy)

    def _build_candidate_pose(self, tx: float, ty: float, r: float, a: float) -> Pose:
        p = Pose()
        p.position.x = tx + r * math.cos(a)
        p.position.y = ty + r * math.sin(a)
        yaw_face = math.atan2(ty - p.position.y, tx - p.position.x)
        p.orientation = self._quaternion_from_yaw(yaw_face)
        return p

    def _generate_wedge_angles(self, yaw: float, half: float, step: float) -> List[float]:
        deltas = [0.0]
        k = 1
        while k * step <= half + 1e-6:
            deltas.extend([k * step, -k * step])
            k += 1
        return [self._normalize_angle(yaw + d) for d in deltas]

    def _generate_full_angles(self, step: float) -> List[float]:
        count = int(round((2.0 * math.pi) / step))
        return [self._normalize_angle(i * step) for i in range(count)]

    def _angle_in_wedge(self, a: float, y: float, h: float) -> bool:
        return abs(self._normalize_angle(a - y)) <= h + 1e-6

    @staticmethod
    def _normalize_angle(a: float) -> float:
        return math.atan2(math.sin(a), math.cos(a))

    @staticmethod
    def _yaw_from_quaternion(q: Quaternion) -> float:
        return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0 - 2.0*(q.y*q.y + q.z*q.z))

    @staticmethod
    def _quaternion_from_yaw(y: float) -> Quaternion:
        return Quaternion(w=math.cos(y*0.5), x=0.0, y=0.0, z=math.sin(y*0.5))

    @staticmethod
    def _parse_vec3(value, default):
        try:
            vals = [float(v) for v in value]
            if len(vals) != 3:
                return default
            return vals
        except Exception:
            return default

    @staticmethod
    def _parse_vec4(value, default):
        try:
            vals = [float(v) for v in value]
            if len(vals) != 4:
                return default
            return vals
        except Exception:
            return default

    def _publish_goal_marker(self, msg: PoseStamped):
        if not self.publish_goal_marker:
            return
        m = Marker()
        m.header = msg.header
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "hand_up_goal"
        m.id = 0
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose = msg.pose
        m.scale.x = self.goal_marker_scale
        m.scale.y = self.goal_marker_scale
        m.scale.z = self.goal_marker_scale
        m.color.r, m.color.g, m.color.b, m.color.a = self.goal_marker_color
        if self.marker_lifetime_sec > 0.0:
            m.lifetime = Duration(seconds=self.marker_lifetime_sec).to_msg()
        self.pub_goal_marker.publish(m)

    def _publish_candidate_markers(self, header, poses: List[Pose]):
        if not self.publish_candidate_markers:
            return
        arr = MarkerArray()
        now = self.get_clock().now().to_msg()
        for i, pose in enumerate(poses):
            m = Marker()
            m.header = header
            m.header.stamp = now
            m.ns = "approach_candidates"
            m.id = i
            m.type = Marker.ARROW
            m.action = Marker.ADD
            m.pose = pose
            m.scale.x, m.scale.y, m.scale.z = self.candidate_marker_scale
            m.color.r, m.color.g, m.color.b, m.color.a = self.candidate_marker_color
            if self.marker_lifetime_sec > 0.0:
                m.lifetime = Duration(seconds=self.marker_lifetime_sec).to_msg()
            arr.markers.append(m)

        for i in range(len(poses), self._last_candidate_marker_count):
            m = Marker()
            m.header = header
            m.header.stamp = now
            m.ns = "approach_candidates"
            m.id = i
            m.action = Marker.DELETE
            arr.markers.append(m)

        self._last_candidate_marker_count = len(poses)
        self.pub_candidate_markers.publish(arr)

    def _clear_candidate_markers(self, frame_id: str):
        if not self.publish_candidate_markers or self._last_candidate_marker_count <= 0:
            return
        header = PoseStamped().header
        header.frame_id = frame_id
        header.stamp = self.get_clock().now().to_msg()
        self._publish_candidate_markers(header, [])

    # --- Action Handling (Nav2 & WavingApproach) ---
    def _on_wave_approach_goal(self, req) -> GoalResponse:
        if not req.start or self._action_goal_handle: return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _on_wave_approach_cancel(self, handle) -> CancelResponse:
        self._stop_action()
        return CancelResponse.ACCEPT

    def _start_action(self):
        self._action_event.clear()
        self._final_rotation_finished_event.clear()  # 이전 실행 상태 초기화
        self._nav_result_event.clear()  # 이전 nav 결과도 초기화

        self._nav_error = ""
        self._action_active = True
        self.sampling_enabled = True
        if self._latest_target_pose and self.costmap:
            self._sample_and_publish(self._latest_target_pose)

    def _stop_action(self):
        self._action_active = False
        self.sampling_enabled = False
        
        # Stop Rotation & Forward
        self._final_rotation_active = False
        self._final_forward_active = False
        if self._rotation_timer: 
            self._rotation_timer.cancel()
            self._rotation_timer = None
        if hasattr(self, '_forward_timer') and self._forward_timer:
            self._forward_timer.cancel()
            self._forward_timer = None
        self.pub_cmd_vel.publish(Twist())
        
        if self._nav_goal_handle: self._nav_goal_handle.cancel_goal_async()
        with self._action_lock: self._action_goal_handle = None

    def _notify_action_success(self, pose: PoseStamped):
        if self._action_active:
            self._action_result_pose = pose
            self._action_event.set()

    def _save_current_robot_pose_as_result(self):
        """
        TF에서 로봇의 현재 pose를 가져와서 action result로 저장
        이 위치로 다시 돌아와서 visual align 서비스만 호출하면 됨
        """
        try:
            # map -> base_frame 변환으로 현재 로봇 위치 획득
            tf = self._tf_buffer.lookup_transform(
                "map", self.base_frame, rclpy.time.Time(), 
                timeout=Duration(seconds=0.5)
            )
            
            result_pose = PoseStamped()
            result_pose.header.stamp = self.get_clock().now().to_msg()
            result_pose.header.frame_id = "map"
            result_pose.pose.position.x = tf.transform.translation.x
            result_pose.pose.position.y = tf.transform.translation.y
            result_pose.pose.position.z = tf.transform.translation.z
            result_pose.pose.orientation = tf.transform.rotation
            
            self._action_result_pose = result_pose
            self.get_logger().info(
                f"[Result Pose] Saved robot pose: ({result_pose.pose.position.x:.2f}, "
                f"{result_pose.pose.position.y:.2f})"
            )
        except Exception as e:
            self.get_logger().warn(f"[Result Pose] Failed to get robot pose from TF: {e}")

    def _start_continuous_replanning(self, frame_id: str):
        """Continuous goal replanning 시작"""
        self._last_progress_time = time.time()
        self._last_robot_position = self._get_robot_xy(frame_id)
        self._last_goal_update_time = time.time()
        
        # 기존 타이머 정리
        if hasattr(self, '_progress_timer') and self._progress_timer is not None:
            self._progress_timer.cancel()
        
        # 1초마다 체크 (goal 업데이트 + stuck 감지)
        self._progress_timer = self.create_timer(1.0, lambda: self._continuous_replanning_check(frame_id))
        self.get_logger().info("[Continuous Replanning] Started")

    def _continuous_replanning_check(self, frame_id: str):
        """주기적으로 goal 업데이트 + stuck 감지"""
        if not self._nav_in_progress:
            if hasattr(self, '_progress_timer') and self._progress_timer is not None:
                self._progress_timer.cancel()
                self._progress_timer = None
            return
        
        current_pos = self._get_robot_xy(frame_id)
        if current_pos is None:
            return
        
        # 현재 goal까지 거리 계산
        if self._current_goal:
            dist_to_goal = math.hypot(
                current_pos[0] - self._current_goal.pose.position.x,
                current_pos[1] - self._current_goal.pose.position.y
            )
            
            # Goal 가까이 오면 업데이트 중단 (lock)
            # Goal 가까이 오면 업데이트 중단 (lock)하고 Visual Align 시작
            if dist_to_goal < self.goal_lock_distance:
                self.get_logger().info(f"Target reached within {dist_to_goal:.2f}m. Switching to Visual Align.")
                self._stop_continuous_replanning()
                self._call_visual_align()
                return
            
            # Goal이 locked가 아니고, 업데이트 주기가 됐으면 리샘플링
            if not self._goal_locked:
                elapsed_since_update = time.time() - self._last_goal_update_time
                if elapsed_since_update >= self.goal_update_interval_sec:
                    self._update_goal_with_new_costmap(frame_id)
        
        # Stuck 감지
        if self._last_robot_position:
            moved_distance = math.hypot(
                current_pos[0] - self._last_robot_position[0],
                current_pos[1] - self._last_robot_position[1]
            )
            
            if moved_distance > self._stuck_check_distance:
                self._last_progress_time = time.time()
                self._last_robot_position = current_pos
            else:
                elapsed = time.time() - self._last_progress_time
                if elapsed > self.replanning_timeout_sec:
                    self.get_logger().warn(f"Stuck detected! (no movement for {elapsed:.1f}s)")
                    self._handle_stuck_situation(frame_id)
        else:
            self._last_robot_position = current_pos

    def _update_goal_with_new_costmap(self, frame_id: str):
        """현재 costmap으로 goal 리샘플링하여 업데이트"""
        if not self._latest_target_pose or not self.costmap:
            return
        
        costmap_frame = self.costmap.header.frame_id or frame_id
        
        # 새로운 best pose와 모든 후보 찾기
        new_goal, candidates = self._find_best_approach_pose()
        
        # 후보들 publish (goal 업데이트 안 해도)
        if candidates:
            header = PoseStamped().header
            header.frame_id = costmap_frame
            header.stamp = self.get_clock().now().to_msg()
            if self.publish_candidates:
                cand_msg = PoseArray(header=header)
                cand_msg.poses = candidates
                self.pub_candidates.publish(cand_msg)
            if self.publish_candidate_markers:
                self._publish_candidate_markers(header, candidates)
        
        if new_goal is None:
            return
        
        # 현재 goal과 비교하여 많이 다르면 업데이트
        if self._current_goal:
            dist_change = math.hypot(
                new_goal.pose.position.x - self._current_goal.pose.position.x,
                new_goal.pose.position.y - self._current_goal.pose.position.y
            )
            if dist_change < 0.3:  # 0.3m 미만 차이면 업데이트 안 함
                self._last_goal_update_time = time.time()
                return
        
        self.get_logger().info(f"Goal updated to ({new_goal.pose.position.x:.2f}, {new_goal.pose.position.y:.2f})")
        self._current_goal = new_goal
        self._last_goal_update_time = time.time()
        
        # Goal marker publish
        self._publish_goal_marker(new_goal)
        
        # 현재 goal 취소하고 새 goal 전송
        if self._nav_goal_handle:
            self._nav_goal_handle.cancel_goal_async()
        self._send_nav_goal(new_goal)

    def _find_best_approach_pose(self) -> Tuple[Optional[PoseStamped], List[Pose]]:
        """현재 costmap에서 최적 approach pose와 모든 후보 반환"""
        if not self._latest_target_pose or not self.costmap:
            return None, []
        
        costmap_frame = self.costmap.header.frame_id or self._latest_target_pose.header.frame_id
        target_x = self._latest_target_pose.pose.position.x
        target_y = self._latest_target_pose.pose.position.y
        target_yaw = self._yaw_from_quaternion(self._latest_target_pose.pose.orientation)
        wedge_yaw = self._normalize_angle(target_yaw + math.pi)
        robot_xy = self._get_robot_xy(costmap_frame)
        
        primary_angles = self._generate_wedge_angles(
            wedge_yaw, math.radians(self.wedge_half_angle_deg), math.radians(self.angle_step_deg)
        )
        
        best_pose = None
        best_score = float('inf')
        all_candidates = []
        
        for radius in self.radii:
            for angle in primary_angles:
                pose = self._build_candidate_pose(target_x, target_y, radius, angle)
                is_valid, avg_cost = self._evaluate_pose(pose.position.x, pose.position.y, costmap_frame)
                if is_valid:
                    all_candidates.append(pose)
                    robot_dist = self._distance_to_robot(robot_xy, pose)
                    score = avg_cost * self.cost_weight + radius * 10.0 + robot_dist
                    if score < best_score:
                        best_score = score
                        best_pose = pose
            if best_pose:
                break
        
        if best_pose:
            out = PoseStamped()
            out.header.stamp = self.get_clock().now().to_msg()
            out.header.frame_id = costmap_frame
            out.pose = best_pose
            return out, all_candidates
        return None, all_candidates

    def _handle_stuck_situation(self, frame_id: str):
        """Stuck 상황 처리 - goal 재계획"""
        self._replanning_count += 1
        
        if self._replanning_count > self.max_replanning_attempts:
            self.get_logger().error(f"Max replanning attempts ({self.max_replanning_attempts}) reached, giving up")
            self._nav_error = "max_replanning_exceeded"
            self._nav_in_progress = False
            self._nav_result_event.set()
            return
        
        self.get_logger().info(f"Replanning attempt {self._replanning_count}/{self.max_replanning_attempts}")
        
        # 현재 goal 취소
        if self._nav_goal_handle:
            self._nav_goal_handle.cancel_goal_async()
        
        # goal lock 해제하고 새로 샘플링
        self._goal_locked = False
        if self._latest_target_pose and self.costmap:
            self.get_logger().info("Re-sampling approach pose with updated costmap")
            self._sample_and_publish(self._latest_target_pose)

    def _send_nav_goal(self, pose: PoseStamped):
        """Nav2에 goal 전송"""
        if not self.nav_client.server_is_ready():
            self.get_logger().error("Nav2 server NOT ready!")
            self._nav_error = "nav2_not_ready"
            return
        
        # 항상 최신 timestamp로 업데이트
        pose.header.stamp = self.get_clock().now().to_msg()
        
        self.get_logger().info(f"Sending goal to ({pose.pose.position.x:.2f}, {pose.pose.position.y:.2f})")
        goal = NavigateToPose.Goal(pose=pose)
        self._nav_in_progress = True
        self._last_progress_time = time.time()
        self._last_robot_position = self._get_robot_xy(pose.header.frame_id)
        
        future = self.nav_client.send_goal_async(goal)
        future.add_done_callback(self._on_nav_goal_response)

    def _on_nav_goal_response(self, fut):
        self.get_logger().info("Nav goal response received")
        handle = fut.result()
        if not handle or not handle.accepted:
            self.get_logger().warn("Nav goal rejected (possibly outside known map)")
            
            # Goal reject 시에도 재계획 시도
            if self._replanning_count < self.max_replanning_attempts:
                self._replanning_count += 1
                self.get_logger().info(f"Replan attempt {self._replanning_count}/{self.max_replanning_attempts} after rejection")
                
                # costmap 업데이트 대기 후 재샘플링
                time.sleep(0.5)
                if self._latest_target_pose and self.costmap:
                    self.get_logger().info("Re-sampling approach pose after goal rejection...")
                    self._sample_and_publish(self._latest_target_pose)
                    return
            
            self._nav_error = "nav_rejected"
            self._nav_in_progress = False
            self._nav_result_event.set()
            return
        self._nav_goal_handle = handle
        self.get_logger().info("Nav goal accepted, waiting for result...")
        handle.get_result_async().add_done_callback(self._on_nav_result)

    def _on_nav_result(self, fut):
        try:
            res = fut.result()
            self.get_logger().info(f"Nav result received: status={res.status}")
        except Exception as e:
            self.get_logger().error(f"Error getting nav result: {e}")
            self._nav_in_progress = False
            self._stop_continuous_replanning()
            return
        
        if self._pending_rotation_start:
            self.get_logger().info(f"Nav2 finished ({res.status}). Starting Visual Align (pending).")
            self._pending_rotation_start = False
            self._nav_in_progress = False
            
            # Visual Align 호출 (기존 Rotation 대체)
            self._call_visual_align()
            return

        if res.status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Nav2 Success! Switching to Visual Align.")
            self._nav_in_progress = False
            self._stop_continuous_replanning()
            # Success 시 Visual Align 호출
            self._call_visual_align()
            # _nav_result_event는 set하지 않음 (Visual Align 완료 후 Action Success 처리)
        elif res.status == GoalStatus.STATUS_CANCELED:
            if self._final_rotation_active:
                self.get_logger().info("Nav canceled for final rotation (Already active).")
                return
            # 취소됨 - goal update로 인한 취소일 수 있음
            # nav_in_progress와 replanning은 유지 (새 goal이 이미 보내짐)
            self.get_logger().info("Nav goal was canceled (goal update in progress)")
            # 새 goal이 이미 _update_goal_with_new_costmap에서 보내졌으므로 아무것도 안 함
        else:
            # status=6 (ABORTED) - replanning 타이머가 돌고 있으면 무시
            if hasattr(self, '_progress_timer') and self._progress_timer is not None:
                self.get_logger().info(f"Nav aborted (status={res.status}) during replanning, ignoring...")
                return
            
            # Navigation 실패
            self._nav_in_progress = False
            self._stop_continuous_replanning()
            self.get_logger().warn(f"Navigation failed with status: {res.status}")
            if self._replanning_count < self.max_replanning_attempts:
                frame_id = self._current_goal.header.frame_id if self._current_goal else "map"
                self._handle_stuck_situation(frame_id)
            else:
                self._nav_result_status = res.status
                self._nav_result_event.set()

    def _stop_continuous_replanning(self):
        """Continuous replanning 타이머 정리"""
        if hasattr(self, '_progress_timer') and self._progress_timer is not None:
            self._progress_timer.cancel()
            self._progress_timer = None

    def _execute_wave_approach(self, goal_handle) -> WavingApproach.Result:
        with self._action_lock: self._action_goal_handle = goal_handle
        self._start_action()
        start_t = time.time()

        try:
            while rclpy.ok() and self._action_active:
                if goal_handle.is_cancel_requested:
                    self._stop_action()
                    goal_handle.canceled()
                    return WavingApproach.Result(success=False, error_message="canceled")

                goal_handle.publish_feedback(WavingApproach.Feedback(current_state="sampling"))

                if self._action_event.wait(timeout=0.1):
                    if self.send_nav_goal:
                        if self._nav_error:
                            self._stop_action()
                            goal_handle.abort()
                            return WavingApproach.Result(success=False, error_message=self._nav_error)
                        # Check Final Sequence Completion
                        if self._final_rotation_finished_event.is_set():
                            self._stop_action()
                            goal_handle.succeed()
                            return WavingApproach.Result(success=True, goal_pose=self._action_result_pose or PoseStamped())

                        # Feedback for Final Sequence
                        if self._final_rotation_active or self._final_forward_active:
                            status = "final_rotation" if self._final_rotation_active else "final_forward"
                            goal_handle.publish_feedback(WavingApproach.Feedback(current_state=status))

                        # Visual Align 중이면 nav_result_event 무시 (이전 goal의 잔여 callback)
                        if self._nav_result_event.is_set():
                            success = (self._nav_result_status == GoalStatus.STATUS_SUCCEEDED)
                            error_msg = "" if success else f"nav_failed_status_{self._nav_result_status}"
                            res = WavingApproach.Result(success=success, goal_pose=self._action_result_pose or PoseStamped(), error_message=error_msg)
                            self._stop_action()
                            if success: goal_handle.succeed()
                            else: goal_handle.abort()
                            return res
                    else:
                        res = WavingApproach.Result(success=True, goal_pose=self._action_result_pose or PoseStamped())
                        self._stop_action()
                        goal_handle.succeed()
                        return res

                if self.action_timeout_sec > 0 and (time.time() - start_t) > self.action_timeout_sec:
                    self._stop_action()
                    goal_handle.abort()
                    return WavingApproach.Result(success=False, error_message="timeout")
        except Exception as e:
            self._stop_action()
            goal_handle.abort()
            return WavingApproach.Result(success=False, error_message=str(e))

        self._stop_action()
        goal_handle.abort()
        return WavingApproach.Result(success=False, error_message="stopped")


    def _do_pre_align_rotation(self) -> bool:
        """
        Map 프레임에서 로봇 위치/방향과 타겟 위치 비교하여 회전
        Returns True if rotation completed, False if failed/skipped
        """
        if not self._latest_target_pose:
            self.get_logger().warn("[Pre-Align] No target pose available")
            return False
        
        try:
            # 1. 로봇의 현재 위치와 방향 (map 프레임)
            tf = self._tf_buffer.lookup_transform(
                "map", self.base_frame, rclpy.time.Time(),
                timeout=Duration(seconds=0.5)
            )
            robot_x = tf.transform.translation.x
            robot_y = tf.transform.translation.y
            robot_yaw = self._yaw_from_quaternion_tf(tf.transform.rotation)
            
            # 2. 타겟 위치 (map 프레임)
            target_x = self._latest_target_pose.pose.position.x
            target_y = self._latest_target_pose.pose.position.y
            
            self.get_logger().info(
                f"[Pre-Align] Robot: ({robot_x:.2f}, {robot_y:.2f}), yaw={math.degrees(robot_yaw):.1f}° | "
                f"Target: ({target_x:.2f}, {target_y:.2f})"
            )
            
            # 3. 로봇에서 타겟으로의 방향 (map 프레임에서)
            dx = target_x - robot_x
            dy = target_y - robot_y
            target_direction = math.atan2(dy, dx)
            
            # 4. 회전해야 할 각도 = 타겟 방향 - 현재 로봇 방향
            rotation_angle = self._normalize_angle(target_direction - robot_yaw)
            
            self.get_logger().info(
                f"[Pre-Align] Target direction: {math.degrees(target_direction):.1f}°, "
                f"Rotation needed: {math.degrees(rotation_angle):.1f}°"
            )
            
        except Exception as e:
            self.get_logger().warn(f"[Pre-Align] TF lookup failed: {e}")
            return False
        
        # 작은 각도면 skip
        angle_tolerance = 0.15  # ~8.5도
        if abs(rotation_angle) < angle_tolerance:
            self.get_logger().info("[Pre-Align] Already aligned, skipping rotation")
            return True
        
        # 파라미터
        angular_speed = 0.35  # rad/s
        publish_rate = 20.0  # Hz (cmd_vel publish 주기)
        
        # 회전 시간 계산
        rotation_time = abs(rotation_angle) / angular_speed
        self.get_logger().info(f"[Pre-Align] Rotating for {rotation_time:.2f}s")
        
        # 회전 방향 결정
        cmd = Twist()
        if rotation_angle > 0:
            cmd.angular.z = angular_speed  # 좌회전 (반시계)
        else:
            cmd.angular.z = -angular_speed  # 우회전 (시계)
        
        # 시간 기반 회전 (cmd_vel을 계속 publish하며 회전)
        start_time = time.time()
        interval = 1.0 / publish_rate
        while (time.time() - start_time) < rotation_time:
            self.pub_cmd_vel.publish(cmd)
            time.sleep(interval)
        
        # 정지 (여러 번 publish로 확실히)
        stop_cmd = Twist()
        for _ in range(3):
            self.pub_cmd_vel.publish(stop_cmd)
            time.sleep(0.05)
        self.get_logger().info("[Pre-Align] Rotation complete!")
        
        return True

    def _yaw_from_quaternion_tf(self, q) -> float:
        """TF quaternion에서 yaw 추출"""
        return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0 - 2.0*(q.y*q.y + q.z*q.z))

    def _call_visual_align(self):
        """
        Pre-Align만 수행하고 Action Success 반환
        (Visual Align은 BT에서 별도 Action으로 호출)
        """
        
        # 먼저 sampling 비활성화 (replanning 중 새 goal 생성 방지)
        self.sampling_enabled = False
        
        # Nav2 먼저 중단 (cmd_vel 충돌 방지)
        self._stop_continuous_replanning()
        if self._nav_goal_handle:
            self.get_logger().info("Canceling Nav2 before Pre-Align...")
            self._nav_goal_handle.cancel_goal_async()
            self._nav_goal_handle = None
        self._nav_in_progress = False
        
        # Nav2 잔여 속도 제거 (빠르게)
        stop_cmd = Twist()
        self.pub_cmd_vel.publish(stop_cmd)
        time.sleep(0.15)
        self.pub_cmd_vel.publish(stop_cmd)
        time.sleep(0.1)
        
        # Pre-align: 타겟 방향으로 대략적 회전
        pre_align_success = self._do_pre_align_rotation()
        if pre_align_success:
            self.get_logger().info("[Pre-Align] Success!")
        else:
            self.get_logger().warn("[Pre-Align] Failed or skipped")
        
        # Pre-align 완료 후 현재 로봇 pose를 action result로 저장
        self._save_current_robot_pose_as_result()
        
        # 바로 Action Success 신호 (Visual Align 호출 제거)
        self.get_logger().info("WavingApproach complete (BT will call VisualAlign separately)")
        self._final_rotation_finished_event.set()



def main(args=None):
    rclpy.init(args=args)
    node = HandUpPoseSampler()
    
    # MultiThreadedExecutor 사용하여 Action callback이 제대로 처리되도록 함
    from rclpy.executors import MultiThreadedExecutor
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == "__main__":
    main()
