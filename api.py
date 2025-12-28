import cv2
import mediapipe as mp
import numpy as np
import sqlite3
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from scipy.spatial.distance import cosine
from datetime import datetime, timedelta
from PIL import Image
from typing import List
import io
import os

from jose import jwt, JWTError
from passlib.context import CryptContext

# ================= CONFIG =================
DB_PATH = "faces.db"
MODEL_PATH = "face_landmarker.task"
DIST_THRESHOLD = 0.10

# ================= JWT CONFIG =================
SECRET_KEY = "Tamim8061"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

# ================= DEMO USER =================
fake_users_db = {
    "admin": {
        "username": "admin",
        "hashed_password": pwd_context.hash("admin123")
    }
}

# ================= FASTAPI APP =================
app = FastAPI(
    title="Enterprise Face Recognition Service",
    description="MediaPipe-powered face recognition backend (JWT secured)",
    version="1.0.0",
    docs_url="/docs",
    redoc_url=None,
    openapi_url="/api-schema"
)

# ================= AUTH HELPERS =================
def verify_password(plain, hashed):
    return pwd_context.verify(plain, hashed)

def authenticate_user(username: str, password: str):
    user = fake_users_db.get(username)
    if not user or not verify_password(password, user["hashed_password"]):
        return None
    return user

def create_access_token(data: dict, expires_delta: timedelta):
    to_encode = data.copy()
    expire = datetime.utcnow() + expires_delta
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401)
        return username
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

# ================= LOGIN =================
@app.post("/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_access_token(
        {"sub": user["username"]},
        timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )

    return {"access_token": token, "token_type": "bearer"}

# ================= DATABASE =================
def load_faces():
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
    c.execute("SELECT name, embedding FROM faces")
    rows = c.fetchall()
    conn.close()

    names, embeddings = [], []
    for name, blob in rows:
        names.append(name)
        embeddings.append(np.frombuffer(blob, dtype=np.float32))
    return names, embeddings

def save_face(name, embedding):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO faces (name, embedding, created_at) VALUES (?, ?, ?)",
        (name, embedding.tobytes(), datetime.now().isoformat())
    )
    conn.commit()
    conn.close()

# ================= EMBEDDING =================
def get_embedding(landmarks):
    vec = []
    for lm in landmarks:
        vec.extend([lm.x, lm.y, lm.z])
    emb = np.array(vec, dtype=np.float32)
    return emb / np.linalg.norm(emb)

# ================= IMAGE UTIL =================
def read_image(file: UploadFile):
    image_bytes = file.file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.array(img)

# ================= MEDIAPIPE =================
from mediapipe.tasks.python import vision, BaseOptions

if not os.path.exists(MODEL_PATH):
    raise RuntimeError("face_landmarker.task model file not found")

landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=5
    )
)

# ================= ROUTES =================
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/faces")
def list_faces(user: str = Depends(get_current_user)):
    names, _ = load_faces()
    return {"registered_faces": names}

@app.post("/register")
def register_face(
    name: str,
    file: UploadFile = File(...),
    user: str = Depends(get_current_user)
):
    image = read_image(file)
    result = landmarker.detect(mp.Image(mp.ImageFormat.SRGB, image))

    if not result.face_landmarks:
        raise HTTPException(status_code=400, detail="No face detected")

    embedding = get_embedding(result.face_landmarks[0])
    save_face(name, embedding)

    return {"message": "Face registered successfully", "name": name}

@app.post("/recognize")
def recognize_face(
    file: UploadFile = File(...),
    user: str = Depends(get_current_user)
):
    image = read_image(file)
    result = landmarker.detect(mp.Image(mp.ImageFormat.SRGB, image))

    if not result.face_landmarks:
        raise HTTPException(status_code=400, detail="No face detected")

    names, embeddings = load_faces()
    responses = []

    for lm in result.face_landmarks:
        emb = get_embedding(lm)
        label = "Unknown"
        similarity = 0.0

        if embeddings:
            dists = [cosine(emb, e) for e in embeddings]
            best = int(np.argmin(dists))

            if dists[best] < DIST_THRESHOLD:
                similarity = float((1 - dists[best]) * 100)
                label = names[best]

        responses.append({
            "name": label,
            "similarity": round(similarity, 2)
        })

    return {"faces": responses}

@app.post("/recognize-batch")
def recognize_batch(
    files: List[UploadFile] = File(...),
    user: str = Depends(get_current_user)
):
    names, embeddings = load_faces()
    batch_results = []

    for file in files:
        image = read_image(file)
        result = landmarker.detect(mp.Image(mp.ImageFormat.SRGB, image))

        faces_out = []

        if result.face_landmarks:
            for lm in result.face_landmarks:
                emb = get_embedding(lm)
                label = "Unknown"
                similarity = 0.0

                if embeddings:
                    dists = [cosine(emb, e) for e in embeddings]
                    best = int(np.argmin(dists))

                    if dists[best] < DIST_THRESHOLD:
                        similarity = float((1 - dists[best]) * 100)
                        label = names[best]

                faces_out.append({
                    "name": label,
                    "similarity": round(similarity, 2)
                })

        batch_results.append({
            "filename": file.filename,
            "faces": faces_out
        })

    return {"results": batch_results}
