import cv2
import os
import csv
import time
import pyttsx3
import numpy as np
from datetime import datetime

IMAGE_PATH = "student_images"
ATTENDANCE_FILE = "attendance.csv"

engine = pyttsx3.init()
last_spoken_time = {}

def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print("Voice error:", e)

speak("Attendance will start now")

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
names = {}
label_id = 0

if not os.path.exists(IMAGE_PATH):
    os.makedirs(IMAGE_PATH)
    print("student_images folder created. Add student images first.")
    exit()

for file in os.listdir(IMAGE_PATH):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(IMAGE_PATH, file)
        name = os.path.splitext(file)[0].upper()

        img = cv2.imread(path)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        detected_faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in detected_faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            faces.append(face)
            labels.append(label_id)
            names[label_id] = name

        label_id += 1

if len(faces) == 0:
    print("No face found in student_images folder.")
    print("Add clear student face images first.")
    exit()

recognizer.train(faces, np.array(labels))

def mark_attendance(name):
    today = datetime.now().strftime("%d-%m-%Y")
    record_exists = False

    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time"])

    with open(ATTENDANCE_FILE, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)

        for row in reader:
            if len(row) >= 2 and row[0] == name and row[1] == today:
                record_exists = True
                break

    if not record_exists:
        now = datetime.now()
        date = now.strftime("%d-%m-%Y")
        current_time_str = now.strftime("%H:%M:%S")

        with open(ATTENDANCE_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([name, date, current_time_str])
        
        print(name, "attendance marked")

    current_time = time.time()

    if name not in last_spoken_time or current_time - last_spoken_time[name] > 10:
        speak(f"{name} attendance marked")
        last_spoken_time[name] = current_time

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()

    if not success:
        print("Camera not opening")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in detected_faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)

        if confidence < 45:
            name = names[label]
            mark_attendance(name)
        else:
            name = "UNKNOWN"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(
            frame,
            name,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("AI Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()