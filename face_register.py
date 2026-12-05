import json
import os
import cv2
import numpy as np


def _load_students(students_file: str = "students.json") -> dict:
    if not os.path.exists(students_file):
        return {}
    try:
        with open(students_file, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def register_face_from_bytes(student_id: str, name: str, image_bytes: bytes) -> tuple[bool, str]:
    students_file = "students.json"
    students = _load_students(students_file)

    if student_id in students or os.path.exists(f"dataset/{student_id}"):
        return False, "Student ID already registered!"

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return False, "Could not decode the captured image."

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(40, 40))

    if len(faces) == 0:
        return False, "No face detected in the photo. Ensure good lighting and look straight at the camera."

    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))

    folder = f"dataset/{student_id}"
    os.makedirs(folder, exist_ok=True)

    variants = [
        face,
        cv2.flip(face, 1),
        cv2.convertScaleAbs(face, alpha=1.08, beta=8),
        cv2.convertScaleAbs(face, alpha=0.92, beta=-8),
        cv2.equalizeHist(face),
    ]
    for idx, variant in enumerate(variants, start=1):
        cv2.imwrite(f"{folder}/{idx}.jpg", variant)

    students[student_id] = name
    with open(students_file, "w", encoding="utf-8") as file:
        json.dump(students, file, indent=4)

    return True, f"{name} registered successfully! ({len(variants)} training face samples saved)."
