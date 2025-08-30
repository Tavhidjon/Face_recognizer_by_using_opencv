import cv2
import os
import json
import numpy as np

model_path = os.path.join('models', 'face_recognizer.yml')
names_path = os.path.join('models', 'names.json')

if not os.path.exists(model_path) or not os.path.exists(names_path):
    print("Face recognition model not found. Please run train_model.py first.")
    exit()

face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.read(model_path)

with open(names_path, 'r') as f:
    names = json.load(f)
    names = {int(k): v for k, v in names.items()}

# Get the exact location of the Haar cascade file using cv2.data
import sys
haar_cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
print(f"Loading Haar cascade from: {haar_cascade_path}")

# Make sure the file exists
if not os.path.exists(haar_cascade_path):
    print(f"Error: Haar cascade file not found at {haar_cascade_path}")
    exit(1)

# Load the cascade classifier
face_cascade = cv2.CascadeClassifier(haar_cascade_path)

# Verify it loaded correctly
if face_cascade.empty():
    print("Error: Could not load face cascade classifier")
    exit(1)
else:
    print("Haar cascade classifier loaded successfully")

cap = cv2.VideoCapture(0)

print("Starting face recognition. Press 'q' to quit.")

confidence_threshold = 70  

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (200, 200))
        
        try:
            label_id, confidence = face_recognizer.predict(face_roi)
            
            match_percentage = max(0, min(100, 100 - confidence/3))
            
            if match_percentage >= confidence_threshold:
                name = names.get(label_id, "Unknown")
                result = "ALLOWED"
                color = (0, 255, 0)  
                
                label_text = f"{name} ({match_percentage:.1f}%)"
            else:
                result = "NOT ALLOWED"
                color = (0, 0, 255)  
                label_text = f"Unknown ({match_percentage:.1f}%)"
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            cv2.putText(frame, label_text, (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            cv2.putText(frame, result, (x, y+h+30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
    
    cv2.imshow('Face Recognition', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
