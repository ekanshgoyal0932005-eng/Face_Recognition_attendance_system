import json
import os
import shutil
import cv2
import numpy as np


def load_students(students_file: str = "students.json") -> dict:
    if not os.path.exists(students_file):
        return {}
    try:
        with open(students_file, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_students(students: dict, students_file: str = "students.json") -> None:
    with open(students_file, "w", encoding="utf-8") as file:
        json.dump(students, file, indent=4)


def register_face_from_bytes(
    student_id: str,
    name: str,
    image_bytes_list: list[bytes] | bytes,
    students_file: str = "students.json",
    dataset_root: str = "dataset",
) -> tuple[bool, str]:
    students = load_students(students_file)

    if student_id in students or os.path.exists(os.path.join(dataset_root, student_id)):
        return False, f"Student ID {student_id} is already registered."

    raw_items = [image_bytes_list] if isinstance(image_bytes_list, (bytes, bytearray)) else list(image_bytes_list)
    if not raw_items:
        return False, "No image captured or uploaded."

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    extracted_faces: list[np.ndarray] = []
    for raw in raw_items:
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(40, 40))
        if len(faces) == 0:
            continue

        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        cropped = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
        normalized = cv2.equalizeHist(cropped)
        extracted_faces.append(normalized)

    if not extracted_faces:
        return False, "No face detected in the photo(s). Ensure clear front lighting and look straight at the camera."

    folder = os.path.join(dataset_root, student_id)
    os.makedirs(folder, exist_ok=True)

    sample_idx = 0
    for face in extracted_faces:
        variants = [
            face,
            cv2.flip(face, 1),
            cv2.convertScaleAbs(face, alpha=1.08, beta=6),
            cv2.convertScaleAbs(face, alpha=0.92, beta=-6),
            cv2.GaussianBlur(face, (3, 3), 0),
        ]
        for variant in variants:
            sample_idx += 1
            cv2.imwrite(os.path.join(folder, f"{sample_idx}.jpg"), variant)

    students[student_id] = name
    save_students(students, students_file)

    return True, f"{name} (ID {student_id}) registered with {sample_idx} normalized training samples."


def delete_student(
    student_id: str,
    students_file: str = "students.json",
    dataset_root: str = "dataset",
) -> tuple[bool, str]:
    students = load_students(students_file)
    if student_id not in students:
        return False, f"Student ID {student_id} not found."

    name = students.pop(student_id)
    save_students(students, students_file)

    folder = os.path.join(dataset_root, student_id)
    if os.path.isdir(folder):
        shutil.rmtree(folder, ignore_errors=True)

    return True, f"Removed {name} (ID {student_id}) and their face dataset."
