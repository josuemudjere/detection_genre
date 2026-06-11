import os
import socket

import cv2
import joblib
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "genre_model.pkl")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
IMAGE_SIZE = (96, 96)
CONFIDENCE_THRESHOLD = 0.65
DISPLAY_LABELS = {
    "men": "Homme",
    "women": "Femme",
}
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FACE_CASCADE = cv2.CascadeClassifier(FACE_CASCADE_PATH)
HOG = cv2.HOGDescriptor(
    _winSize=IMAGE_SIZE,
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

data = joblib.load(MODEL_PATH)
model = data["model"]
model_ready = data.get("model_ready", model is not None)
min_faces_per_class = data.get("min_faces_per_class", 5)
file_counts = data.get("file_counts", {})
face_counts = data.get("face_counts", {})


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


def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, False

    img, face_detected = crop_largest_human_face(img)
    if not face_detected:
        return None, False

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, IMAGE_SIZE)
    img = cv2.equalizeHist(img)
    features = HOG.compute(img).flatten().reshape(1, -1)
    return features, face_detected


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    if not model_ready:
        return jsonify(
            {
                "prediction": "Incertain",
                "confidence": 0,
                "face_detected": False,
                "message": (
                    "Le modèle n'a pas assez de vrais visages étiquetés pour donner "
                    f"un résultat fiable. Fichiers trouvés: {file_counts}. "
                    f"Visages humains détectés: {face_counts}. Ajoutez au moins "
                    f"{min_faces_per_class} visages clairs dans chaque classe puis "
                    "relancez l'entraînement."
                ),
            }
        )

    features, face_detected = preprocess_image(filepath)
    if features is None or not face_detected:
        return jsonify(
            {
                "prediction": "Incertain",
                "confidence": 0,
                "face_detected": False,
                "message": "Aucun visage humain clair n'a été détecté dans cette image.",
            }
        )

    probabilities = model.predict_proba(features)[0]
    best_index = probabilities.argmax()
    prediction = model.classes_[best_index]
    confidence = float(probabilities[best_index])
    result = DISPLAY_LABELS.get(prediction, "Inconnu")

    if confidence < CONFIDENCE_THRESHOLD or not face_detected:
        result = "Incertain"

    return jsonify(
        {
            "prediction": result,
            "confidence": round(confidence * 100, 1),
            "face_detected": face_detected,
            "message": "Analyse terminée.",
        }
    )


def pick_port(preferred_port):
    port = preferred_port
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port += 1


if __name__ == "__main__":
    preferred_port = int(os.environ.get("PORT", "5000"))
    port = pick_port(preferred_port)
    if port != preferred_port:
        print(f"Port {preferred_port} occupied, using {port} instead.")
    app.run(debug=True, host="0.0.0.0", port=port, use_reloader=False)
