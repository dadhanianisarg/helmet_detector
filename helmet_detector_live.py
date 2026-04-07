import cv2
import math
import cvzone
from ultralytics import YOLO

# Load YOLO model with custom weights
model = YOLO("best.pt")

# Define class names
classNames = ['With Helmet', 'Without Helmet']

# Initialize video capture from laptop camera
# Use 0 for the default camera, 1, 2, etc. for additional cameras if available
cap = cv2.VideoCapture(0)

# Optional: Set camera resolution for better performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Starting live helmet detection from camera...")
print("Press 'q' to quit the application")

while True:
    success, img = cap.read()
    
    if not success:
        print("Failed to capture frame from camera")
        break
    
    # Run YOLO detection
    results = model(img, stream=True)
    
    # Process detections
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Calculate width and height for bounding box
            w, h = x2 - x1, y2 - y1
            
            # Draw corner rectangle
            cvzone.cornerRect(img, (x1, y1, w, h))
            
            # Get confidence score and class
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])

            # Draw label with confidence score
            cvzone.putTextRect(img, f'{classNames[cls]} {conf}', 
                             (max(0, x1), max(35, y1)), 
                             scale=1, thickness=1)

    # Display the frame with detections
    cv2.imshow("Live Helmet Detection", img)
    
    # Press 'q' to exit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("Exiting live helmet detection...")
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
print("Camera released. Application closed.")
