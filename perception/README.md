# Perception Package

객체 탐지(Object Detection)를 위한 ROS2 패키지입니다.

## 🎯 개요

두 가지 탐지 모드를 지원합니다:
- **Closed-set (YOLO)**: 사전 정의된 클래스 빠른 탐지
- **Open-set (GroundedSAM2)**: 텍스트 프롬프트 기반 유연한 탐지

---

## 🔄 모드 전환

두 노드는 `/detection_node/use_open_set` 토픽으로 상호 배타적으로 동작합니다:

```bash
# YOLO 모드 (기본, closed-set)
ros2 topic pub /detection_node/use_open_set std_msgs/Bool "{data: false}" --once

# GroundedSAM2 모드 (open-set)
ros2 topic pub /detection_node/use_open_set std_msgs/Bool "{data: true}" --once
```

---

## 📦 노드 구성

### 1. YOLO Node (`yolo_node`)

YOLO 기반 실시간 객체 탐지.

**파라미터:**
| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `image_topic` | `/camera/.../color/image_raw` | 입력 이미지 토픽 |
| `image_type` | `raw` | 이미지 타입 (`raw` / `compressed`) |
| `model_path` | `yolov8n.pt` | YOLO 모델 경로 |
| `confidence_threshold` | `0.5` | 탐지 신뢰도 임계값 |

**토픽:**
| 토픽 | 타입 | 방향 | 설명 |
|------|------|------|------|
| `/detection_node/use_open_set` | `Bool` | 구독 | 모드 전환 |
| `/detection_node/detections` | `Detection2DArray` | 발행 | 탐지 결과 |
| `/detection_node/debug_image` | `Image` | 발행 | 시각화 이미지 |

---

### 2. GroundedSAM2 Node (`groundedsam2_node`)

GroundingDINO + SAM2 기반 open-set 탐지 및 트래킹.

**특징:**
- 텍스트 프롬프트로 임의 객체 탐지
- SAM2로 정밀 세그멘테이션
- 객체 트래킹 지원
- 3D 포인트클라우드 생성

**파라미터:**
| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `image_topic` | `/camera/.../color/image_raw` | 입력 이미지 토픽 |
| `depth_topic` | `/camera/.../aligned_depth_to_color/image_raw` | 깊이 이미지 |
| `box_threshold` | `0.35` | 탐지 박스 임계값 |
| `text_threshold` | `0.25` | 텍스트 매칭 임계값 |
| `search_timeout_sec` | `10.0` | 탐색 타임아웃 |

**토픽:**
| 토픽 | 타입 | 방향 | 설명 |
|------|------|------|------|
| `/detection_node/use_open_set` | `Bool` | 구독 | 모드 전환 |
| `/detection_node/search` | `String` | 구독 | 탐색 프롬프트 |
| `/detection_node/stop` | `Bool` | 구독 | 탐색/트래킹 중지 |
| `/detection_node/detections` | `Detection2DArray` | 발행 | 탐지 결과 |
| `/detection_node/debug_image` | `Image` | 발행 | 시각화 이미지 |
| `/detection_node/status` | `String` | 발행 | 현재 상태 |
| `/detection_node/pointcloud` | `PointCloud2` | 발행 | 객체 3D 포인트클라우드 |

**프롬프트 형식 (GroundingDINO):**
```bash
# 단일 객체
ros2 topic pub /detection_node/search std_msgs/String "{data: 'apple'}" --once

# 복수 객체 (마침표로 구분)
ros2 topic pub /detection_node/search std_msgs/String "{data: 'red apple. green bottle.'}" --once
```

---

### 3. Depth EMA (`Depth_ema.py`)

깊이 이미지 노이즈 필터링 (Exponential Moving Average).

**기능:**
- 시간적 필터링으로 깊이 노이즈 감소
- 안정적인 거리 추정 제공

**토픽:**
| 토픽 | 방향 | 설명 |
|------|------|------|
| `/camera/.../aligned_depth_to_color/image_raw` | 구독 | 원본 깊이 |
| `/camera/.../filtered_depth` | 발행 | 필터링된 깊이 |

---

## 🚀 실행

```bash
# YOLO 노드
ros2 run perception yolo_node

# GroundedSAM2 노드
ros2 run perception groundedsam2_node

# 깊이 필터링 노드
ros2 run perception Depth_ema
```

---

## 📊 출력 데이터 형식

### Detection2DArray
```yaml
header:
  stamp: ...
  frame_id: "camera_color_optical_frame"
detections:
  - bbox:
      center: {x: 320.0, y: 240.0, theta: 0.0}
      size_x: 100.0
      size_y: 150.0
    results:
      - hypothesis:
          class_id: "person"
          score: 0.95
```

---

## ⚙️ 모델 설정

### YOLO 모델 변경
```python
# yolo.py 파라미터
model_path: "/path/to/your/model.pt"
```

### GroundingDINO + SAM2 경로
```python
# groundedsam2.py 상단
GROUNDED_SAM2_PATH = "/path/to/Grounded-SAM-2"
```

---

## 🔧 의존성

```bash
# YOLO
pip install ultralytics

# GroundedSAM2 (별도 설치 필요)
# https://github.com/IDEA-Research/Grounded-SAM-2
```

---

## 📝 변경 이력

### 2026-02-07
- README 문서 작성
- 노드별 파라미터 및 토픽 정리
