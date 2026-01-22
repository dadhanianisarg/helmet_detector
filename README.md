# 🚴‍♂️ Bike Helmet Detection Project in Python

A computer vision project that detects whether a bike rider is wearing a helmet or not using **Python**, **YOLOv8**, and **OpenCV**.  
This system works on **images**, **videos**, and **real-time webcam streams** using a custom-trained YOLO model.

---

## 📑 Table of Contents

1. Introduction  
2. Problem Statement  
3. Solution Overview  
4. Features  
5. Technologies Used  
6. Project Structure  
7. Installation & Setup  
8. Dataset & Training  
9. Image Helmet Detection  
10. Video / Real-Time Detection  
11. Output  
12. Notes & Future Scope  
13. Credits  
14. License  

---

## 🧠 Introduction

Road accidents involving two-wheelers are increasing due to the lack of helmet usage.  
Manual monitoring is inefficient and error-prone.

This project uses **Deep Learning & Computer Vision** to automatically detect helmet usage and can be integrated with:
- Traffic surveillance systems
- Smart city solutions
- Law enforcement automation

---

## ❓ Problem Statement

- Helmet checking manually is difficult
- High traffic density
- Human error & low scalability
- Need for real-time automated solution

---

## 💡 Solution Overview

We use a **YOLOv8 object detection model** trained on a helmet dataset to classify:
- **With Helmet**
- **Without Helmet**

The model processes images or video frames and draws bounding boxes with confidence scores.

---

## ⚙️ Features

✔ Helmet detection in images  
✔ Real-time helmet detection using webcam  
✔ Video file processing  
✔ High-speed YOLO detection  
✔ Bounding box with confidence score  
✔ Easy to integrate & scalable  

---

## 🛠️ Technologies Used

- Python  
- YOLOv8 (Ultralytics)  
- OpenCV  
- PyTorch  
- NumPy  
- CVZone  
- Roboflow Dataset  
- Google Colab (for training)

---

## 📁 Project Structure
BikeHelmetDetector/ │ ├── Weights/ │   └── best.pt                  # Trained YOLO model │ ├── Media/ │   ├── riders_1.jpg │   ├── riders_2.jpg │   └── traffic.mp4 │ ├── helmet_detector.py           # Image detection script ├── helmet_detector_video.py     # Video / webcam detection ├── requirements.txt └── README.md
Copy code

---

## 📥 Installation & Setup

### Step 1: Clone Repository
```bash
git clone https://github.com/your-username/BikeHelmetDetector.git
cd BikeHelmetDetector
Step 2: Install Dependencies
Copy code
Bash
pip install -r requirements.txt
📦 Required Python Libraries
Copy code
Bash
pip install ultralytics opencv-python torch torchvision numpy matplotlib seaborn cvzone pandas tqdm PyYAML scipy
📊 Dataset & Training
Dataset source: Roboflow – Bike Helmet Detection
Classes:
With Helmet
Without Helmet
Training (YOLOv8)
Copy code
Bash
yolo task=detect mode=train model=yolov8l.pt data=data.yaml epochs=100 imgsz=640
After training:
Download best.pt
Place it inside Weights/
🖼️ Helmet Detection on Images
Copy code
Python
import cv2
import cvzone
from ultralytics import YOLO

model = YOLO("Weights/best.pt")
classNames = ['With Helmet', 'Without Helmet']

img = cv2.imread("Media/riders_1.jpg")
results = model(img)

for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1))
        conf = round(box.conf[0].item(), 2)
        cls = int(box.cls[0].item())
        cvzone.putTextRect(img, f"{classNames[cls]} {conf}", (x1, y1-10))

cv2.imshow("Helmet Detection", img)
cv2.waitKey(0)
🎥 Video / Real-Time Helmet Detection
Copy code
Python
import cv2
import cvzone
from ultralytics import YOLO

cap = cv2.VideoCapture(0)  # Use 0 for webcam or path for video
model = YOLO("Weights/best.pt")
classNames = ['With Helmet', 'Without Helmet']

while True:
    success, img = cap.read()
    results = model(img, stream=True)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1))
            conf = round(box.conf[0].item(), 2)
            cls = int(box.cls[0].item())
            cvzone.putTextRect(img, f"{classNames[cls]} {conf}", (x1, y1-10))

    cv2.imshow("Helmet Detection", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
📤 Output
Green box → With Helmet
Red box → Without Helmet
Confidence score displayed
🚀 Future Enhancements
Number plate recognition
Automatic challan system
Cloud-based deployment
Mobile app integration
Higher accuracy with larger dataset
