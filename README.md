# RoboCup Perception

This package is for Our robot to perceive the environment.

## Package List

| Package | Description |
|--------|------|
| [`perception`](./perception) | Object Detection |
| [`human_utils`](./human_utils) | Human Interaction |
|[`dino_detection`](./dino_detection)|Object Detection for Grasping |

---

## System Information

```
┌─────────────────────────────────────────────────────────────────┐
│                     RoboCup Perception                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │            perception or dino_detection                 │   │
│  │  ┌─────────────┐  ┌──────────────────┐  ┌────────────┐  │   │
│  │  │   YOLO      │  │  GroundedSAM2    │  │  Depth EMA │  │   │
│  │  │  (closed)   │◄─┤  (open-set)      │  │  (filter)  │  │   │
│  │  └─────────────┘  └──────────────────┘  └────────────┘  │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│                              ▼                                  │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                   human_utils                            │   │
│  │  ┌────────────┐ ┌────────────┐ ┌──────────────────────┐ │   │
│  │  │ Hand-up    │ │ Human      │ │ Visual Align         │ │   │
│  │  │ Detection  │ │ Following  │ │ (Servoing)           │ │   │
│  │  └────────────┘ └────────────┘ └──────────────────────┘ │   │
│  │  ┌────────────┐ ┌────────────────────────────────────┐  │   │
│  │  │ Pose       │ │ Human State Detector               │  │   │
│  │  │ Sampler    │ │ (YOLO + Skeleton)                  │  │   │
│  │  └────────────┘ └────────────────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Dependencies

### ROS2 Packages
- `sensor_msgs`, `geometry_msgs`, `vision_msgs`
- `nav2_msgs` (navigation)
- `inha_interfaces` (custom message/action)

### Python Packages
- `ultralytics` (YOLO)
- `torch`, `torchvision`
- `opencv-python`
- `numpy`

### External Models (perception package)
- **YOLO**: `yolov8n.pt` (or custom model)
- **GroundingDINO**: Open-set detection
- **SAM2**: Segment Anything Model 2

---

##  build

```bash
cd ~/ros2_ws
colcon build --packages-select inha_interfaces perception human_utils
source install/setup.bash
```

---

## Key Features Summary

### Object Detection (perception)

| Node | Function | Mode |
|------|----------|------|
| `yolo_node` | Real-time object detection | Closed-set (fixed classes) |
| `groundedsam2_node` | Open-set detection + tracking | Open-set (text prompt) |

### Object Detection for Grasping (dino_detection)

| Node | Function | Mode |
|------|----------|------|
| `grounded_dino_node` | Open-vocabulary object detection for grasping | Open-set (text prompt) |

**Parameters:**
| Parameter | Default | Description |
|-----------|---------|-------------|
| `text_prompt` | `"cup . bottle ."` | Text prompt for object detection (separate objects with `.`) |
| `box_threshold` | `0.35` | Confidence threshold for bounding boxes |
| `text_threshold` | `0.25` | Confidence threshold for text matching |
| `process_rate` | `5.0` | Processing rate in Hz |

### Human Detection (human_utils)

| Node | Function |
|------|----------|
| `human_state_detector` | Human state detection (STANDING, HAND_UP, etc.) |
| `hand_up_publisher` | Publishes image + bbox when hand-raised person detected |
| `hand_up_pose_sampler` | Samples approach pose for hand-raised person |
| `human_following_node` | Human tracking and following |
| `visual_align` | Visual servoing alignment |

---

## Topics and Actions

### perception Topics
```
/detection_node/detections      # Detection2DArray
/detection_node/debug_image     # Debug image
```

### dino_detection Topics
```
/grounded_dino/detections       # Detection2DArray (open-vocabulary detection)
/grounded_dino/result           # Annotated debug image
```

### human_utils Topics
```
/human/hand_up_detected         # Hand-raised person detection status
/human/hand_up_goal             # Hand-raised person 3D position
```

### Primary Actions
```
perception/waving               # Start to detect who is waving
perception/waving_approach      # Start to approach who is waving
```
