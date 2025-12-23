# Smart Spectacles - AI Navigation System

An AI-powered navigation and scene understanding system for visually impaired users.

## Features

- **Zero-Shot Object Detection**: Uses YOLOE for detecting any object via voice commands
- **SLAM Navigation**: Real-time visual SLAM with path planning and obstacle avoidance
- **Voice Captioning**: Scene understanding using Moondream2 VLM
- **Audio Guidance**: Clock-face directional guidance and step-by-step navigation
- **Voice Control**: Wake word detection with speech recognition

## Modules

- `SLAM_Module/` - Visual SLAM and navigation system
- `VideoCaptioning/` - Scene understanding with Moondream2
- `nlu_module_package/` - Natural Language Understanding for intent classification
- `main.py` - Main application entry point

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download models to D: drive (configured in code)

3. Run the system:
```bash
python main.py
```

## Voice Commands

- "Computer, navigate me to the [object]" - Start navigation
- "Computer, describe the scene" - Scene captioning
- "Computer, what is in front of me" - Object detection

## Hardware Requirements

- NVIDIA GPU with CUDA support (RTX 3050 or better recommended)
- Webcam or USB camera
- Microphone for voice commands
- Speakers/headphones for audio guidance

## License

MIT License
