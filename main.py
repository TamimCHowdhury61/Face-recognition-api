

import cv2
import mediapipe as mp
import numpy as np
import sqlite3
import os
from scipy.spatial.distance import cosine
from collections import deque
from datetime import datetime

# ================= CONFIG =================
DB_PATH = "faces.db"
KNOWN_DIR = "known_faces"
MODEL_PATH = "face_landmarker.task"

DIST_THRESHOLD = 0.10
SMOOTH_FRAMES = 7
TRACK_TTL = 15

BLINK_EAR_THRESHOLD = 0.20

# ================= DATABASE =================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            embedding BLOB,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_face(name, embedding):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO faces (name, embedding, created_at) VALUES (?, ?, ?)",
        (name, embedding.tobytes(), datetime.now().isoformat())
    )
    conn.commit()
    conn.close()

def load_faces():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT name, embedding FROM faces")
    rows = c.fetchall()
    conn.close()

    names, embeds = [], []
    for n, b in rows:
        names.append(n)
        embeds.append(np.frombuffer(b, dtype=np.float32))
    return names, embeds

# ================= EMBEDDING =================
def get_embedding(landmarks):
    vec = []
    for lm in landmarks:
        vec.extend([lm.x, lm.y, lm.z])
    emb = np.array(vec, dtype=np.float32)
    return emb / np.linalg.norm(emb)

# ================= BLINK =================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(lm, idx):
    p = [np.array([lm[i].x, lm[i].y]) for i in idx]
    v = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3])
    return v / (2.0 * h)

def detect_blink(lm):
    ear = (eye_aspect_ratio(lm, LEFT_EYE) + eye_aspect_ratio(lm, RIGHT_EYE)) / 2
    return ear < BLINK_EAR_THRESHOLD

# ================= DRAW =================
def draw_box(frame, lm, label, color=(0,255,0)):
    h, w, _ = frame.shape
    xs = [int(p.x * w) for p in lm]
    ys = [int(p.y * h) for p in lm]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)

    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
    cv2.putText(frame, label, (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return (x1, y1, x2, y2)

# ================= IOU TRACKING =================
def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    if ix1 >= ix2 or iy1 >= iy2:
        return 0
    inter = (ix2-ix1)*(iy2-iy1)
    union = (ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return inter/union

# ================= LOAD KNOWN IMAGES =================
def load_known_images(landmarker):
    if not os.path.exists(KNOWN_DIR):
        return

    for f in os.listdir(KNOWN_DIR):
        if not f.lower().endswith((".jpg",".png")):
            continue
        name = os.path.splitext(f)[0]
        img = cv2.imread(os.path.join(KNOWN_DIR,f))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = landmarker.detect(mp.Image(mp.ImageFormat.SRGB, rgb))
        if res.face_landmarks:
            save_face(name, get_embedding(res.face_landmarks[0]))
            print(f"[LOADED] {name} from image")

# ================= REGISTER =================
def register_face(landmarker, cap):
    name = input("Enter name: ").strip()
    samples = []

    for _ in range(15):
        ret, frame = cap.read()
        if not ret:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect(mp.Image(mp.ImageFormat.SRGB, rgb))
        if res.face_landmarks:
            samples.append(get_embedding(res.face_landmarks[0]))
        cv2.waitKey(150)

    if samples:
        save_face(name, np.mean(samples, axis=0))
        print(f"[REGISTERED] {name}")

# ================= MAIN =================
def main():
    init_db()

    from mediapipe.tasks.python import vision, BaseOptions
    landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=5
        )
    )

    load_known_images(landmarker)
    names, embeds = load_faces()

    cap = cv2.VideoCapture(0)
    print("\nr = register | q = quit\n")

    tracks = {}
    next_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect(mp.Image(mp.ImageFormat.SRGB, rgb))
        detections = []

        if res.face_landmarks:
            for lm in res.face_landmarks:
                box = draw_box(frame, lm, "")
                detections.append((lm, box))

        updated = {}

        for lm, box in detections:
            tid = None
            for k,v in tracks.items():
                if iou(box, v["box"]) > 0.3:
                    tid = k
                    break

            if tid is None:
                tid = next_id
                next_id += 1
                updated[tid] = {
                    "box": box,
                    "dists": deque(maxlen=SMOOTH_FRAMES),
                    "name": "Unknown",
                    "blink": False,
                    "ttl": TRACK_TTL
                }
            else:
                updated[tid] = tracks[tid]
                updated[tid]["box"] = box
                updated[tid]["ttl"] = TRACK_TTL

            emb = get_embedding(lm)
            if embeds:
                dists = [cosine(emb,e) for e in embeds]
                best = int(np.argmin(dists))
                updated[tid]["dists"].append(dists[best])

                avg_dist = np.mean(updated[tid]["dists"])
                if avg_dist < DIST_THRESHOLD:
                    sim = (1-avg_dist)*100
                    updated[tid]["name"] = f"{names[best]} | {sim:.1f}%"
                else:
                    updated[tid]["name"] = "Unknown"

            if detect_blink(lm):
                updated[tid]["blink"] = True

            label = updated[tid]["name"]
            if updated[tid]["blink"]:
                label += " | LIVE"

            draw_box(frame, lm, label)

        tracks = {k:v for k,v in updated.items() if v["ttl"]>0}

        cv2.imshow("Face Recognition (Stable + Smooth + Track)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            register_face(landmarker, cap)
            names, embeds = load_faces()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
