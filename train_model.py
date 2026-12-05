import os
import cv2
import numpy as np


def train_recognition_model(
    dataset_path: str = "dataset",
    model_path: str = "trainer/face_model.yml",
) -> tuple[bool, str]:
    if not os.path.exists(dataset_path):
        return False, "No dataset folder found. Register at least one student first."

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []

    for student_id in os.listdir(dataset_path):
        student_folder = os.path.join(dataset_path, student_id)
        if not os.path.isdir(student_folder) or not student_id.isdigit():
            continue

        for image_name in os.listdir(student_folder):
            image_path = os.path.join(student_folder, image_name)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                faces.append(image)
                labels.append(int(student_id))

    if len(faces) == 0:
        return False, "No face images found! Register a student first."

    recognizer.train(faces, np.array(labels))
    os.makedirs(os.path.dirname(model_path) or "trainer", exist_ok=True)
    recognizer.save(model_path)
    return True, f"Face recognition model trained successfully on {len(faces)} face samples!"


if __name__ == "__main__":
    ok, msg = train_recognition_model()
    print(msg)
