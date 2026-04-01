import cv2
from ultralytics import YOLO
import datetime
import csv
import os
import numpy as np


model = YOLO('yolov8n-face.pt')  

# CSV file for attendance
CSV_FILE = 'attendance.csv'

# Initialize CSV if not exists
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ID', 'Date', 'Time'])

# List for seen faces (storing center coordinates)
seen_faces = []

def update_or_add_face(center, threshold=200):
    """Update existing face position or add new face if far enough"""
    for i, seen_center in enumerate(seen_faces):
        distance = ((center[0] - seen_center[0])**2 + (center[1] - seen_center[1])**2)**0.5
        if distance < threshold:
            seen_faces[i] = center  # Update position
            return False  # Not new
    seen_faces.append(center)
    return True  # New face

def mark_attendance(face_id):
    """Mark attendance for a face ID"""
    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    
    with open(CSV_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([face_id, date, time])
    
    print(f"Attendance marked for {face_id} at {time}")

def preprocess_frame(frame):
    """Basic preprocessing for low-light conditions"""
    # Convert to LAB color space
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    # Merge and convert back
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced

def detect_and_track_faces(frame):
    """Detect faces and track for attendance"""
    global seen_faces
    
    # Preprocess frame
    frame = preprocess_frame(frame)
    
    # Run YOLO detection
    results = model(frame, conf=0.5)  # Confidence threshold
    
    faces_detected = 0
    attendance_marked = False
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            
            # Calculate center
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            
            # Check if this face is new
            if update_or_add_face(center):
                face_id = f"Face_{len(seen_faces)}"
                mark_attendance(face_id)
                attendance_marked = True
                
                # Optional: Save snapshot
                face_img = frame[int(y1):int(y2), int(x1):int(x2)]
                if face_img.size > 0:
                    cv2.imwrite(f'snapshots/{face_id}_{datetime.datetime.now().strftime("%H%M%S")}.jpg', face_img)
            
            # Draw bounding box
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            
            # Display confidence
            cv2.putText(frame, f'{conf:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            faces_detected += 1
    
    # Display count
    cv2.putText(frame, f'Detected Students: {len(seen_faces)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    if attendance_marked:
        cv2.putText(frame, 'Attendance Marked', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return frame, faces_detected

def main():
    """Main function to run the attendance system"""
    # Create snapshots directory
    os.makedirs('snapshots', exist_ok=True)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Smart Attendance System started. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect and track faces
        processed_frame, faces_count = detect_and_track_faces(frame)
        
        # Display the frame
        cv2.imshow('Smart Attendance System', processed_frame)
        
        # Break on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("System stopped.")

if __name__ == "__main__":
    main()