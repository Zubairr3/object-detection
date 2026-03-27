# Real-time Object Detection with YOLOv8

This project provides a simple script for real-time object detection using the YOLOv8 model from Ultralytics.

## Features

- Real-time object detection on webcam feed
- Displays detected objects with bounding boxes and labels
- Prints detection results with confidence scores to console
- Customizable model and camera selection
- "Press 'q' to exit" instruction displayed on video

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/object-detection.git
   cd object-detection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the default script:
```bash
python object_detection.py
```

Use command-line options:
```bash
python object_detection.py --model yolov8s.pt --camera 1
```

- `--model`: Specify YOLO model (default: yolov8n.pt)
- `--camera`: Camera index (default: 0)

Press 'q' in the video window to exit.

## Requirements

- Python 3.8 or higher
- Webcam or video device
- Dependencies listed in `requirements.txt`

## Example Output

```
2026-03-27 12:00:00 - INFO - Loading model: yolov8n.pt
2026-03-27 12:00:05 - INFO - Camera opened at index 0
2026-03-27 12:00:05 - INFO - Starting object detection loop. Press 'q' in the window to exit.
Frame: 2 detections
  person: 0.85
  chair: 0.72
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.