# Real-Time Multi-Object Detection and Tracking System

A real-time object detection and tracking system for video analysis. It uses the
pretrained **YOLOv8** model (Ultralytics) to detect objects in every frame and the
**ByteTrack** tracker to give each object a persistent ID across frames. It works with
a live webcam or a video file, and shows boxes, labels, IDs, movement trails and live
FPS in real time. Possible uses include traffic monitoring, crowd analysis and
surveillance.

## Features

- **Object detection:** YOLOv8 (n / s / m models) detects objects in each frame.
- **Multi-object tracking:** ByteTrack assigns a unique ID to each object and keeps it
  even when objects overlap or are hidden for a short time.
- **Movement trails:** the recent path of every tracked object is drawn on the video.
- **Performance metrics:** live FPS overlay, plus a summary at the end with average FPS,
  detections per class and unique tracked objects per class.
- **Configurable parameters:** confidence threshold, IoU threshold, maximum detections,
  model size, and tracking on/off.
- **Multiple inputs:** webcam or video file.
- **Output saving:** save the annotated video (`--save`) and metrics as JSON (`--metrics`).
- **Logging:** events and errors are printed and written to `object_detection.log`.

## Tech Stack

Python, YOLOv8 (Ultralytics), ByteTrack, OpenCV, NumPy.

## Installation

```bash
git clone <your-repo-url>
cd REAL-TIME-MULTI-OBJECT-TRACKING-SYSTEM
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

The YOLOv8 weights (`yolov8s.pt`) are downloaded automatically the first time you run
the program. On first use, Ultralytics may also install the `lap` package needed by
ByteTrack.

## Usage

```bash
# Interactive: the program asks for camera or video file
python ipcv_mini_project.py

# Webcam
python ipcv_mini_project.py --source 0

# Video file, save the result and metrics
python ipcv_mini_project.py --source cars.mp4 --save output.mp4 --metrics metrics.json

# Faster model, stricter confidence, no window (for servers)
python ipcv_mini_project.py --source cars.mp4 --model yolov8n --conf 0.6 --no-display
```

| Option | Meaning | Default |
|---|---|---|
| `--source` | camera index or video file path | asks you |
| `--model` | `yolov8n`, `yolov8s`, `yolov8m` | `yolov8s` |
| `--conf` | confidence threshold | `0.5` |
| `--iou` | IoU threshold | `0.45` |
| `--max-det` | maximum detections per frame | `300` |
| `--no-track` | detection only, without tracking | off |
| `--save [PATH]` | save annotated video | off (`output.mp4` if no path) |
| `--metrics PATH` | save summary metrics as JSON | off |
| `--no-display` | do not open a window | off |

Press **q** in the video window to quit.

If your webcam does not open, run `python cameratest.py` to find the correct camera index.

## Project Structure

```
ipcv_mini_project.py   Main detection + tracking program
cameratest.py          Helper to find working camera indexes
requirements.txt       Python dependencies
```

## Screenshots

<img width="745" height="418" alt="image" src="https://github.com/user-attachments/assets/fa53e50f-8d0a-402b-9194-feb653e25631" />
<img width="748" height="296" alt="image" src="https://github.com/user-attachments/assets/0de1361b-9f34-42ac-8dbd-a807590343f7" />
<img width="753" height="434" alt="image" src="https://github.com/user-attachments/assets/c8d244d8-62ab-49c4-8c6b-603842075756" />

## Limitations

- Detects only the 80 COCO classes that the pretrained YOLOv8 model knows.
- Speed depends on your hardware; a GPU gives much higher FPS than a CPU.
- Tracking can swap IDs when many similar objects cross paths in crowded scenes.
