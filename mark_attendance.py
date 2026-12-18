import json
import os
from datetime import datetime
import cv2
import numpy as np
import pandas as pd


def mark_manual_attendance(
    student_id: str,
    name: str,
    attendance_file: str = "attendance/attendance.csv",
) -> tuple[bool, str]:
    os.makedirs(os.path.dirname(attendance_file) or "attendance", exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")

    if os.path.exists(attendance_file):
        existing = pd.read_csv(attendance_file)
        if not existing.empty and "Date" in existing.columns and "Student ID" in existing.columns:
            already = existing[
                (existing["Date"].astype(str) == today)
                & (existing["Student ID"].astype(str) == str(student_id))
            ]
            if not already.empty:
                return False, f"{name} is already marked present today ({today})."

    now = datetime.now()
    record = {
        "Student ID": str(student_id),
        "Name": name,
        "Date": today,
        "Time": now.strftime("%H:%M:%S"),
    }
    pd.DataFrame([record]).to_csv(
        attendance_file,
        mode="a",
        header=not os.path.exists(attendance_file),
        index=False,
    )
    return True, f"Marked {name} present for {today} at {record['Time']}."


def recognize_and_mark_from_bytes(
    image_bytes: bytes,
    model_path: str = "trainer/face_model.yml",
    students_file: str = "students.json",
    attendance_file: str = "attendance/attendance.csv",
    confidence_threshold: float = 85.0,
) -> tuple[bool, str, np.ndarray | None, list[dict]]:
    if not os.path.exists(model_path):
        return False, "Trained model not found. Register students with photos and train the model first.", None, []

    if not os.path.exists(students_file):
        return False, "No registered students found. Register a student first.", None, []

    with open(students_file, "r", encoding="utf-8") as file:
        students = json.load(file)

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return False, "Could not decode the captured photo.", None, []

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(40, 40))

    if len(faces) == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return False, "No face detected in the snapshot. Try brighter lighting and face the camera directly.", rgb, []

    os.makedirs(os.path.dirname(attendance_file) or "attendance", exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")

    marked = set()
    if os.path.exists(attendance_file):
        old_df = pd.read_csv(attendance_file)
        if not old_df.empty and "Date" in old_df.columns and "Student ID" in old_df.columns:
            marked = set(old_df[old_df["Date"].astype(str) == today]["Student ID"].astype(str))

    recognized = []
    for (x, y, w, h) in faces:
        face = cv2.equalizeHist(cv2.resize(gray[y : y + h, x : x + w], (200, 200)))
        student_id, confidence = recognizer.predict(face)

        if confidence <= confidence_threshold and str(student_id) in students:
            name = students[str(student_id)]
            match_pct = max(0, min(99, round(100 - (confidence * 0.65))))
            label = f"{name} ({match_pct}%)"
            color = (16, 185, 129)

            already_marked = str(student_id) in marked
            if not already_marked:
                now = datetime.now()
                record = {
                    "Student ID": str(student_id),
                    "Name": name,
                    "Date": today,
                    "Time": now.strftime("%H:%M:%S"),
                }
                pd.DataFrame([record]).to_csv(
                    attendance_file,
                    mode="a",
                    header=not os.path.exists(attendance_file),
                    index=False,
                )
                marked.add(str(student_id))

            recognized.append(
                {
                    "student_id": str(student_id),
                    "name": name,
                    "confidence": round(float(confidence), 2),
                    "match_pct": match_pct,
                    "already_marked": already_marked,
                }
            )
        else:
            label = f"Unknown ({round(float(confidence), 1)})"
            color = (239, 68, 68)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            label,
            (x, max(24, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if not recognized:
        return False, "Face detected, but confidence did not match any registered student.", rgb, []

    summary = ", ".join(
        f"{item['name']} ({'already marked today' if item['already_marked'] else 'marked present'})"
        for item in recognized
    )
    return True, f"Attendance processed: {summary}", rgb, recognized
