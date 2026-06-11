import os

import cv2
import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


IMAGE_SIZE = (96, 96)
MODEL_PATH = os.path.join("models", "genre_model.pkl")
CATEGORIES = ("men", "women")
MIN_FACES_PER_CLASS = 3
N_NEIGHBORS = 3
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FACE_CASCADE = cv2.CascadeClassifier(FACE_CASCADE_PATH)
HOG = cv2.HOGDescriptor(
    _winSize=IMAGE_SIZE,
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)


def normalize_face(face_img):
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMAGE_SIZE)
    gray = cv2.equalizeHist(gray)
    return gray


def rotate_image(gray, angle):
    height, width = gray.shape[:2]
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def augment_face(gray):
    variants = [
        gray,
        cv2.flip(gray, 1),
        cv2.convertScaleAbs(gray, alpha=1.12, beta=8),
        cv2.convertScaleAbs(gray, alpha=0.9, beta=-8),
        rotate_image(gray, -5),
        rotate_image(gray, 5),
    ]
    return variants


def compute_hog(gray):
    return HOG.compute(gray).flatten()


def crop_largest_human_face(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    detection_scale = 1.0
    detection_gray = gray

    if max(height, width) < 600:
        detection_scale = 600 / max(height, width)
        detection_gray = cv2.resize(
            gray,
            (int(width * detection_scale), int(height * detection_scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    detected_faces = FACE_CASCADE.detectMultiScale(
        detection_gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(30, 30),
    )

    if len(detected_faces) == 0:
        return img, False

    x, y, w, h = max(detected_faces, key=lambda face: face[2] * face[3])
    x = int(x / detection_scale)
    y = int(y / detection_scale)
    w = int(w / detection_scale)
    h = int(h / detection_scale)
    padding = int(max(w, h) * 0.18)
    x1 = max(x - padding, 0)
    y1 = max(y - padding, 0)
    x2 = min(x + w + padding, img.shape[1])
    y2 = min(y + h + padding, img.shape[0])

    return img[y1:y2, x1:x2], True


def extract_face(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, False

    img, face_detected = crop_largest_human_face(img)
    if not face_detected:
        return None, False

    return normalize_face(img), True


def load_images(data_dir):
    features = []
    original_features = []
    original_labels = []
    labels = []
    face_counts = {category: 0 for category in CATEGORIES}
    file_counts = {category: 0 for category in CATEGORIES}
    readable_counts = {category: 0 for category in CATEGORIES}
    accepted_files = {category: [] for category in CATEGORIES}
    rejected_files = {category: [] for category in CATEGORIES}

    for category in CATEGORIES:
        category_dir = os.path.join(data_dir, category)
        if not os.path.isdir(category_dir):
            continue

        for img_name in os.listdir(category_dir):
            img_path = os.path.join(category_dir, img_name)
            if not os.path.isfile(img_path):
                continue

            file_counts[category] += 1
            if cv2.imread(img_path) is not None:
                readable_counts[category] += 1

            face, face_detected = extract_face(img_path)
            if face is None:
                rejected_files[category].append(img_name)
                continue

            if not face_detected:
                rejected_files[category].append(img_name)
                continue

            original_features.append(compute_hog(face))
            original_labels.append(category)
            for variant in augment_face(face):
                features.append(compute_hog(variant))
                labels.append(category)

            face_counts[category] += 1
            accepted_files[category].append(img_name)

    return (
        np.array(features),
        np.array(labels),
        np.array(original_features),
        np.array(original_labels),
        file_counts,
        readable_counts,
        face_counts,
        accepted_files,
        rejected_files,
    )


def save_unusable_model(file_counts, readable_counts, face_counts):
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {
            "model": None,
            "image_size": IMAGE_SIZE,
            "feature_type": "face_hog",
            "categories": CATEGORIES,
            "model_ready": False,
            "file_counts": file_counts,
            "readable_counts": readable_counts,
            "face_counts": face_counts,
            "min_faces_per_class": MIN_FACES_PER_CLASS,
        },
        MODEL_PATH,
    )


def train_model():
    print("Loading images...")
    (
        x_train,
        y_train,
        x_original,
        y_original,
        file_counts,
        readable_counts,
        face_counts,
        accepted_files,
        rejected_files,
    ) = load_images("data")

    print(f"Image files found: {file_counts}")
    print(f"Readable images found: {readable_counts}")
    print(f"Human faces detected: {face_counts}")
    print(f"Accepted training files: {accepted_files}")
    print(f"Rejected files without a clear human face: {rejected_files}")
    if any(face_counts[category] < MIN_FACES_PER_CLASS for category in CATEGORIES):
        save_unusable_model(file_counts, readable_counts, face_counts)
        print(
            "Not enough human face images to train safely. "
            f"Add at least {MIN_FACES_PER_CLASS} clear face photos per class."
        )
        print(f"Disabled model saved to {MODEL_PATH}")
        return

    print(f"Training face classifier with {len(x_train)} augmented samples from {len(x_original)} faces...")
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                KNeighborsClassifier(
                    n_neighbors=min(N_NEIGHBORS, len(x_train)),
                    weights="distance",
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)

    accuracy = model.score(x_original, y_original)
    print(f"Accuracy on original faces: {accuracy:.2%}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "image_size": IMAGE_SIZE,
            "feature_type": "face_hog",
            "categories": CATEGORIES,
            "model_ready": True,
            "classifier_name": "knn_distance",
            "file_counts": file_counts,
            "readable_counts": readable_counts,
            "face_counts": face_counts,
            "augmented_sample_count": int(len(x_train)),
            "min_faces_per_class": MIN_FACES_PER_CLASS,
            "n_neighbors": int(min(N_NEIGHBORS, len(x_train))),
        },
        MODEL_PATH,
    )
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
