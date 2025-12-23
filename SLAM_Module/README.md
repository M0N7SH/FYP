# Smart Spectacles Navigation System

A complete Visual SLAM-based navigation system for smart spectacles with object detection and voice guidance capabilities.

## Features

### 🎯 Core Navigation Pipeline
- **Visual SLAM**: Real-time camera pose estimation and 3D mapping using ORB features
- **Object Detection**: YOLO-based detection of navigation-relevant objects
- **Path Planning**: Artificial potential field-based path planning with obstacle avoidance
- **Voice Guidance**: Text-to-speech navigation instructions and obstacle warnings

### 🔧 Technical Capabilities
- Real-time video processing and analysis
- 3D map building and localization
- Multi-object tracking and distance estimation
- Intelligent path planning around obstacles
- Contextual voice guidance system
- Camera calibration utilities
- Performance monitoring and debugging

## Installation

### 1. Clone Repository
```bash
git clone <repository-url>
cd smart-spectacles-navigation
```

### 2. Create Virtual Environment
```bash
python -m venv smart_spectacles_env
smart_spectacles_env\Scripts\activate  # Windows
# or
source smart_spectacles_env/bin/activate  # Linux/Mac
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download YOLO Model (Optional)
The system will automatically download YOLOv8n on first run, or you can specify a custom model path in the configuration.

## Quick Start

### Basic Usage
```bash
python main.py
```

### Camera Calibration (Recommended)
```bash
# Live calibration with checkerboard
python main.py --calibrate --num-images 20

# Or calibrate from existing images
python main.py --calibrate --calibration-images ./calibration_images/
```

### Custom Configuration
```bash
python main.py --config custom_config.yaml
```

## Controls

### Navigation Controls
- **1-5**: Set target objects (person, chair, bottle, cup, car)
- **C**: Clear current navigation target
- **SPACE**: Pause/Resume system
- **R**: Reset navigation system
- **S**: Save current SLAM session

### Voice Controls
- **V**: Toggle voice guidance on/off
- **+/-**: Increase/decrease voice volume

### System Controls
- **ESC/Q**: Quit application
- **D**: Toggle debug mode
- **I**: Show system information

## Architecture

### System Components

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Video Input   │───▶│   Visual SLAM    │───▶│  Pose Tracking  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│Object Detection │    │   Map Building   │    │  Path Planning  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 ▼
                    ┌─────────────────────┐
                    │   Voice Guidance    │
                    └─────────────────────┘
```

### Module Structure

```
src/
├── navigation/
│   ├── slam/
│   │   └── visual_slam.py          # Visual SLAM implementation
│   ├── object_detection/
│   │   └── detector.py             # YOLO-based object detection
│   ├── path_planning/
│   │   └── planner.py              # Path planning with obstacle avoidance
│   ├── guidance/
│   │   └── voice_guidance.py       # Text-to-speech guidance system
│   └── navigation_system.py        # Main navigation coordinator
├── utils/
│   └── camera_calibration.py       # Camera calibration utilities
└── config/
    └── config.yaml                 # System configuration
```

## Configuration

The system uses YAML configuration files. Key settings include:

### Camera Settings
```yaml
camera:
  device_id: 0
  width: 640
  height: 480
  fps: 30
  calibration_file: "camera_calibration.npz"
```

### Detection Settings
```yaml
detection:
  model_path: "yolov8n.pt"
  confidence_threshold: 0.5
  priority_objects:
    - person
    - chair
    - bottle
    - cup
```

### Voice Settings
```yaml
voice:
  enabled: true
  rate: 150
  volume: 0.9
  guidance_update_interval: 2.0
```

## API Usage

### Basic Navigation System
```python
from src.navigation.navigation_system import NavigationSystem
from src.utils.camera_calibration import CameraCalibrator

# Load camera calibration
camera_matrix, dist_coeffs = CameraCalibrator.get_default_calibration(640, 480)

# Initialize navigation system
nav_system = NavigationSystem(camera_matrix, dist_coeffs)

# Process video frames
while True:
    ret, frame = camera.read()
    if ret:
        annotated_frame, nav_state = nav_system.process_frame(frame)
        cv2.imshow('Navigation', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
```

### Set Navigation Target
```python
# Set target object to find
nav_system.set_target_object('chair')

# Clear target
nav_system.clear_target()

# Get system status
status = nav_system.get_system_status()
print(f"Navigation mode: {status['navigation_mode']}")
```

## Advanced Features

### Custom Object Detection
```python
from src.navigation.object_detection.detector import ObjectDetector

detector = ObjectDetector(model_path='custom_model.pt')
detections = detector.detect_objects(frame)

# Filter for specific objects
chairs = detector.get_target_object(detections, 'chair')
```

### Manual Path Planning
```python
from src.navigation.path_planning.planner import PathPlanner

planner = PathPlanner(safety_distance=1.5)
planner.set_goal('bottle', target_position=np.array([2, 0, 3]))
path = planner.plan_path()
```

### Voice Guidance Control
```python
from src.navigation.guidance.voice_guidance import VoiceGuidance

voice = VoiceGuidance()
voice.announce_navigation({'instruction': 'Turn left to find the chair'})
voice.announce_obstacle('person', 'ahead', distance=1.2)
```

## Performance Optimization

### System Requirements
- **CPU**: Multi-core processor (Intel i5 or equivalent)
- **RAM**: 4GB minimum, 8GB recommended
- **Camera**: USB webcam or integrated camera
- **OS**: Windows 10+, Ubuntu 18.04+, macOS 10.14+

### Performance Tips
1. **Camera Resolution**: Lower resolution (640x480) for better performance
2. **YOLO Model**: Use YOLOv8n for speed, YOLOv8s/m for accuracy
3. **Feature Count**: Reduce ORB features for faster SLAM
4. **Voice Guidance**: Disable if not needed to save CPU

### Monitoring Performance
```python
status = nav_system.get_system_status()
print(f"Processing FPS: {status['processing_fps']:.1f}")
print(f"Map points: {status['map_points']}")
```

## Troubleshooting

### Common Issues

#### Camera Not Found
```bash
# Check available cameras
python -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"
```

#### YOLO Model Download Issues
```bash
# Manually download model
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

#### Voice Guidance Not Working
```bash
# Install TTS engine
pip install pyttsx3

# Test TTS
python -c "import pyttsx3; engine = pyttsx3.init(); engine.say('Test'); engine.runAndWait()"
```

#### Poor SLAM Performance
- Ensure good lighting conditions
- Avoid textureless environments
- Move camera smoothly
- Calibrate camera properly

### Debug Mode
Enable debug mode for detailed logging:
```bash
python main.py --config debug_config.yaml
```

Or press 'D' during runtime to toggle debug mode.

## Development

### Adding New Object Types
1. Update `navigation_classes` in `detector.py`
2. Add to `priority_objects` in configuration
3. Update voice guidance messages

### Custom Path Planning
Extend the `PathPlanner` class:
```python
class CustomPlanner(PathPlanner):
    def _custom_planning_algorithm(self):
        # Implement custom planning logic
        pass
```

### Integration with Hardware
The system is designed to integrate with:
- Smart glasses displays
- IMU sensors for improved tracking
- Depth cameras for better obstacle detection
- GPS for outdoor navigation

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes with proper testing
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenCV for computer vision capabilities
- Ultralytics YOLO for object detection
- Open3D for 3D processing
- pyttsx3 for text-to-speech functionality

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review existing GitHub issues
3. Create a new issue with detailed description

---

**Note**: This system is designed for research and development purposes. For production use in assistive devices, additional safety measures and testing are recommended.