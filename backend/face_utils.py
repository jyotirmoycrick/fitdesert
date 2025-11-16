import numpy as np
import cv2
from deepface import DeepFace
import mediapipe as mp
from typing import List

mp_face = mp.solutions.face_detection


# ---------------------------
# Denoise + normalize contrast (ESP32-CAM fix)
# ---------------------------
def preprocess_noisy_face(face):
    """Denoise and normalize contrast for low-quality inputs (e.g., ESP32-CAM)."""
    face = cv2.fastNlMeansDenoisingColored(face, None, 15, 15, 7, 21)  # was 10,10
    face = cv2.cvtColor(face, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(face)
    y = cv2.equalizeHist(y)
    face = cv2.merge([y, cr, cb])
    face = cv2.cvtColor(face, cv2.COLOR_YCrCb2RGB)
    return face


# ---------------------------
# Data augmentation (for training robustness)
# ---------------------------
def augment_face(face):
    aug_faces = [face, cv2.flip(face, 1)]
    bright = cv2.convertScaleAbs(face, alpha=1.3, beta=15)
    dark = cv2.convertScaleAbs(face, alpha=0.7, beta=-20)
    blur = cv2.GaussianBlur(face, (3, 3), 0)
    contrast = cv2.convertScaleAbs(face, alpha=1.5, beta=0)
    aug_faces.extend([bright, dark, blur, contrast])
    return aug_faces


# ---------------------------
# Detect and crop with MediaPipe
# ---------------------------
def extract_face_with_mediapipe(image_bytes: bytes):
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image data")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        results = detector.process(img_rgb)
        if not results.detections:
            return None

        box = results.detections[0].location_data.relative_bounding_box
        h, w, _ = img_rgb.shape

        x1 = max(0, int(box.xmin * w))
        y1 = max(0, int(box.ymin * h))
        x2 = min(w, int((box.xmin + box.width) * w))
        y2 = min(h, int((box.ymin + box.height) * h))

        pad_x = int(0.25 * (x2 - x1))
        pad_y = int(0.25 * (y2 - y1))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)

        face = img_rgb[y1:y2, x1:x2]
        if face.size == 0:
            return None

        # ✅ Preprocess after cropping
        face = preprocess_noisy_face(face)
        face = cv2.resize(face, (160, 160))
        return face


# ---------------------------
# Generate ArcFace embeddings
# ---------------------------
def get_face_encodings_from_bytes(image_bytes: bytes) -> List[List[float]]:
    face = extract_face_with_mediapipe(image_bytes)
    if face is None:
        return []

    try:
        face = cv2.GaussianBlur(face, (1,1), 0)
        results = DeepFace.represent(
            img_path=face,
            model_name="ArcFace",
            detector_backend="skip",
            enforce_detection=False,
            align=True,
        )
        embeddings = [res["embedding"] for res in results]
        if len(embeddings) > 0:
            emb = np.array(embeddings[0])
            emb /= np.linalg.norm(emb)  # ✅ normalize explicitly
            embeddings = [emb.tolist()]
            print(f"[face_utils] embedding_len={len(emb)} sample_head5={emb[:5]}")
        return embeddings
    except Exception as e:
        print("[DeepFace error]", e)
        return []


# ---------------------------
# Compare encodings (hybrid cosine + angle)
# ---------------------------
def compare_encodings(known_encoding, candidate_encoding, tolerance: float = 0.35):
    known = np.array(known_encoding, dtype=float)
    cand = np.array(candidate_encoding, dtype=float)
    known /= np.linalg.norm(known)
    cand /= np.linalg.norm(cand)
    cosine_distance = 1 - np.dot(known, cand)
    angle = np.degrees(np.arccos(1 - cosine_distance))
    hybrid_score = (cosine_distance * 0.7) + (angle / 180.0 * 0.3)
    return hybrid_score <= tolerance


# ---------------------------
# Bulk matching across all members
# ---------------------------
def bulk_match(candidate_encoding, known_encodings, tolerance: float = 0.45):
    cand = np.array(candidate_encoding, dtype=float)
    cand /= np.linalg.norm(cand)

    best = None
    best_dist = float("inf")

    for person in known_encodings:
        enc_list = person.get("face_encodings", [])
        if not enc_list and person.get("face_encoding"):
            enc_list = [person["face_encoding"]]

        for enc in enc_list:
            e = np.array(enc, dtype=float)
            e /= np.linalg.norm(e)
            dist = 1 - np.dot(e, cand)

            if dist < best_dist:
                best_dist = dist
                best = person

    if best is None:
        return None

    return {
        "member_id": best["member_id"],
        "name": best.get("name"),
        "distance": float(best_dist),
        "match": best_dist <= tolerance,
    }
