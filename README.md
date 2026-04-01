# Smart Attendance System using YOLO-based Face Detection

This project implements a real-time smart attendance system using YOLOv8 for face detection, OpenCV for video processing, and simple tracking for attendance marking.

## Features

- Real-time face detection using YOLOv8
- Multiple face detection with bounding boxes and confidence scores
- Simple face tracking to assign unique IDs
- Attendance logging to CSV file
- Live display of detected student count
- Optional face snapshots
- Basic low-light preprocessing

## Requirements

- Python 3.7+
- Webcam

## Installation

1. Ensure Python 3.7+ is installed on your system.

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   Or if using python3 specifically:
   ```
   python3 -m pip install -r requirements.txt
   ```

3. Download the YOLOv8 face detection model:
   - Go to https://github.com/akanametov/yolov8-face/releases
   - Download `yolov8n-face.pt` (recommended for speed)
   - Place the `yolov8n-face.pt` file in the project directory
   
   Alternatively, you can download it directly using curl (if available):
   ```
   curl -L -o yolov8n-face.pt https://github.com/akanametov/yolov8-face/releases/download/v0.0.0/yolov8n-face.pt
   ```

## Usage

1. Open a terminal and navigate to the project directory:
   ```
   cd "/Users/kushagrasingh/Desktop/SE Mini Project"
   ```

2. Run the attendance system:
   ```
   /usr/local/bin/python3 main.py
   ```
   
   If that doesn't work, try:
   ```
   python3 main.py
   ```

3. The webcam will open, and the system will start detecting faces.

4. Press 'q' to quit the application.

## How it Works

- The system captures live video from the webcam.
- YOLOv8 detects faces in each frame.
- For each detected face, it draws a bounding box and displays the confidence score.
- Simple tracking assigns a unique ID to each new face based on position.
- Attendance is marked in `attendance.csv` when a new face is detected.
- The screen displays the number of detected students and "Attendance Marked" when a new face is registered.

## CSV Format

The attendance data is saved in `attendance.csv` with the following format:

```
ID,Date,Time
Face_1,2023-10-01,14:30:25
Face_2,2023-10-01,14:30:28
```

## Optional Features

- **Face Snapshots**: Detected faces are saved as JPEG images in the `snapshots/` directory.
- **Low-light Handling**: Basic image enhancement is applied to improve detection in low-light conditions.

## Performance

The system is optimized for real-time performance with minimal lag. The YOLOv8 nano model provides fast inference while maintaining good accuracy.

## Troubleshooting

- If the webcam doesn't open, check that it's not being used by another application.
- If face detection is poor, try adjusting the confidence threshold in the code (currently set to 0.5).
- For better performance in low light, ensure good lighting or adjust the preprocessing parameters.

## Dependencies

- ultralytics: For YOLOv8 model
- opencv-python: For video capture and image processing
- numpy: For numerical operations