import cv2
import os
import numpy as np

if not os.path.exists('data'):
    os.makedirs('data')

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

name = input("Enter the person's name: ")
user_data_dir = os.path.join('data', name)

if not os.path.exists(user_data_dir):
    os.makedirs(user_data_dir)

count = 0
total_samples = 50 

print("Collecting face samples. Look at the camera and move your face slightly...")
print("Press 'q' to quit at any time.")

while count < total_samples:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        if count < total_samples:
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200, 200))
            img_path = os.path.join(user_data_dir, f"{name}_{count}.jpg")
            cv2.imwrite(img_path, face_img)
            count += 1
    
    cv2.putText(frame, f"Captured: {count}/{total_samples}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('Collecting Faces', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    if count % 5 == 0:
        print(f"Captured {count}/{total_samples} images")

cap.release()
cv2.destroyAllWindows()

print(f"Successfully collected {count} face samples for {name}")
