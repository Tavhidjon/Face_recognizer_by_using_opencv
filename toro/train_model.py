import cv2
import os
import numpy as np
from PIL import Image

def get_training_data(data_folder):
    faces = []
    labels = []
    names = {}
    label_id = 0
    
    for root, dirs, files in os.walk(data_folder):
        for dir_name in dirs:
            person_folder = os.path.join(root, dir_name)
            names[label_id] = dir_name
            
            for filename in os.listdir(person_folder):
                if filename.endswith('.jpg') or filename.endswith('.png'):
                    image_path = os.path.join(person_folder, filename)
                    
                    pil_image = Image.open(image_path).convert('L')  
                    image_np = np.array(pil_image, 'uint8')
                    
                    faces.append(image_np)
                    labels.append(label_id)
            
            label_id += 1
    
    return faces, labels, names

if not os.path.exists('models'):
    os.makedirs('models')

print("Preparing training data...")
faces, labels, names = get_training_data('data')

if len(faces) == 0:
    print("No training data found. Please run collect_faces.py first.")
    exit()

print("Training the face recognizer...")
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.train(faces, np.array(labels))

model_path = os.path.join('models', 'face_recognizer.yml')
face_recognizer.save(model_path)

import json
with open(os.path.join('models', 'names.json'), 'w') as f:
    json.dump(names, f)

print(f"Model trained and saved to {model_path}")
print(f"Recognized {len(names)} people: {', '.join(names.values())}")
