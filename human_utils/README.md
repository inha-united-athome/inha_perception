# Human Utils Package

ROS2 패키지로, 손든 사람(Hand-up) 감지 및 접근 포즈 샘플링 기능을 제공합니다.

## 개요

이 패키지는 RoboCup@Home 환경에서 손을 흔드는 사람을 감지하고 해당 사람에게 접근하기 위한 노드들을 포함합니다.

## 노드 구성

### 1. Human State Detector (`human_state_detector_git_node`)

YOLO 기반 사람 감지 및 스켈레톤 분석을 통해 사람의 상태(손들기 등)를 판별합니다.

**주요 파라미터:**
- `image_topic`: 카메라 이미지 토픽 (default: `/camera/camera_head/color/image_raw/compressed`)
- `camera_info_topic`: 카메라 정보 토픽 (default: `/camera/camera_head/color/camera_info`)
- `depth_topic`: 깊이 이미지 토픽 (default: `/camera/camera_head/aligned_depth_to_color/image_raw`)
- `camera_frame`: 카메라 프레임 (default: `camera_head_color_optical_frame`)

**발행 토픽:**
- `/human/hand_up_detected` (Bool): 손든 사람 감지 여부
- `/human/hand_up_bbox` (Float32MultiArray): 손든 사람의 bounding box [x1, y1, x2, y2]

---

### 2. Hand Up Publisher (`hand_up_publisher`)

손든 사람이 감지되면 이미지와 bounding box를 함께 발행하고, `Waving` 액션 서버를 제공합니다.

**주요 파라미터:**
- `image_topic`: 카메라 이미지 토픽 (default: `/camera/camera/color/image_raw/compressed`)
- `output_topic`: 출력 토픽 (default: `/human/hand_up_image_bbox`)
- `continuous_publish`: 연속 발행 여부 (default: `true`)
- `publish_rate`: 발행 주기 Hz (default: `2.0`)
- `waving_action_name`: 액션 이름 (default: `perception/waving`)
- `resume_topic`: 재개 토픽 (default: `/human/resume`)
- `action_timeout_sec`: 액션 타임아웃 (default: `0.0`, 무제한)

**구독 토픽:**
- `/human/hand_up_detected` (Bool)
- `/human/hand_up_bbox` (Float32MultiArray)
- `{image_topic}` (CompressedImage)

**발행 토픽:**
- `{output_topic}` (ImageBbox)
- `{resume_topic}` (Bool)

**액션 서버:**
- `{waving_action_name}` (`inha_interfaces/action/Waving`)
  - **Goal:** `bool start` - true로 설정하면 손든 사람 감지 시작
  - **Result:** 
    - `bool success` - 성공 여부
    - `string error_message` - 에러 메시지
  - **Feedback:** `string current_state` - 현재 상태 (예: "waiting_for_hand_up")

---

### 3. Hand Up Pose Sampler (`hand_up_pose_sampler_node`)

손든 사람의 3D 좌표를 기반으로 로봇이 접근할 수 있는 안전한 포즈를 샘플링하고, `WaveApproach` 액션 서버를 제공합니다.

**알고리즘:**
1. 사람 위치 중심으로 반지름 1.3m ~ 1.7m 구간에서 15도 간격으로 후보 포즈 생성
2. 사람이 바라보는 방향 기준 ±60도 부채꼴 영역 우선 탐색
3. 로컬 코스트맵에서 장애물이 없는 위치 선택
4. (옵션) Nav2를 통해 해당 위치로 이동

**주요 파라미터:**
- `input_pose_topic`: 타겟 포즈 입력 토픽 (default: `/human/hand_up_goal`)
- `output_pose_topic`: 접근 포즈 출력 토픽 (default: `/human/approach_pose`)
- `candidates_topic`: 후보 포즈 토픽 (default: `/human/approach_pose_candidates`)
- `costmap_topic`: 로컬 코스트맵 토픽 (default: `/local_costmap/costmap`)
- `enable_topic`: 샘플링 활성화 토픽 (default: `/human/pose_sampling_enable`)
- `radii`: 샘플링 반지름 리스트 (default: `[1.3, 1.4, 1.5, 1.6, 1.7]`)
- `angle_step_deg`: 각도 스텝 (default: `15.0`)
- `wedge_half_angle_deg`: 부채꼴 반각 (default: `60.0`)
- `footprint_radius`: 로봇 풋프린트 반지름 (default: `0.30`)
- `wave_approach_action_name`: 액션 이름 (default: `perception/waveapproach`)
- `nav_action_name`: Nav2 액션 이름 (default: `/navigate_to_pose`)
- `send_nav_goal`: Nav2로 goal 전송 여부 (default: `true`)

**구독 토픽:**
- `{input_pose_topic}` (PoseStamped)
- `{costmap_topic}` (OccupancyGrid)
- `{enable_topic}` (Bool)

**발행 토픽:**
- `{output_pose_topic}` (PoseStamped)
- `{candidates_topic}` (PoseArray)

**액션 서버:**
- `{wave_approach_action_name}` (`inha_interfaces/action/WaveApproach`)
  - **Goal:** `bool start` - true로 설정하면 접근 포즈 샘플링 및 이동 시작
  - **Result:** 
    - `bool success` - 성공 여부
    - `string error_message` - 에러 메시지
    - `geometry_msgs/PoseStamped goal_pose` - 최종 접근 포즈
  - **Feedback:** `string current_state` - 현재 상태 (예: "sampling")

**액션 클라이언트:**
- `/navigate_to_pose` (nav2_msgs/action/NavigateToPose)

---

## 사용하는 인터페이스

### inha_interfaces/action/Waving
```
# Goal
bool start
---
# Result
bool success
string error_message
---
# Feedback
string current_state
```

### inha_interfaces/action/WaveApproach
```
# Goal
bool start
---
# Result
bool success
string error_message
geometry_msgs/PoseStamped goal_pose
---
# Feedback
string current_state
```

### inha_interfaces/msg/ImageBbox
- `sensor_msgs/CompressedImage inha_image`
- `vision_msgs/BoundingBox2D inha_bbox`

---

## 런치 파일

### `handup_detect.launch.py`

세 개의 노드를 동시에 실행합니다:

```bash
ros2 launch human_utils handup_detect.launch.py
```

---

## 빌드 및 실행

```bash
# 빌드
cd ~/ros2_ws
colcon build --packages-select human_utils inha_interfaces

# 실행
source install/setup.bash
ros2 launch human_utils handup_detect.launch.py
```

---

## 액션 호출 예시

### Waving 액션 (손든 사람 감지 대기)
```bash
ros2 action send_goal /perception/waving inha_interfaces/action/Waving "{start: true}"
```

### WaveApproach 액션 (손든 사람에게 접근)
```bash
ros2 action send_goal /perception/waveapproach inha_interfaces/action/WaveApproach "{start: true}"
```

---

## 변경 이력

### 2026-01-28
- `Waving` 액션: `mode` 필드 대신 `start` 필드 사용하도록 변경
- `hand_up_publisher.py`: `Waving` 액션 서버 수정
  - Goal에서 `start` 필드 체크로 변경
  - Result에서 불필요한 `goal_pose` 제거
  - 기본 액션 이름: `perception/waving`
- `handup_sampler.py`: `Waving` → `WaveApproach` 액션으로 변경
  - `WaveApproach` 액션 사용 (Result에 `goal_pose` 포함)
  - Goal에서 `start` 필드 체크로 변경
  - 기본 액션 이름: `perception/waveapproach`
