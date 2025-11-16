# face_knn_utils.py
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
import joblib
import os

MODEL_PATH = "face_knn_model.pkl"

def train_knn_model(members):
    X, y = [], []
    for m in members:
        encs = m.get("face_encodings", [])
        for e in encs:
            X.append(e)
            y.append(m["_id"])
    if not X:
        raise ValueError("No embeddings for training")
    knn = KNeighborsClassifier(
    n_neighbors=3,
    metric="cosine",      # change from "euclidean"
    weights="distance"
    )
    knn.fit(np.array(X), np.array(y))
    joblib.dump(knn, MODEL_PATH)
    print(f"[KNN] Trained on {len(X)} samples for {len(set(y))} members.")
    return knn

def load_knn_model():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        print("[KNN] load failed:", e)
        return None
