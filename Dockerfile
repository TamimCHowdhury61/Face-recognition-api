# ---------- Base image ----------
FROM python:3.10-slim

# ---------- System dependencies ----------
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ---------- Working directory ----------
WORKDIR /app

# ---------- Copy files ----------
COPY api.py .
COPY face_landmarker.task .
COPY faces.db .

# ---------- Install Python dependencies ----------
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    python-multipart \
    pillow \
    numpy \
    scipy \
    mediapipe \
    opencv-python-headless

# ---------- Expose port ----------
EXPOSE 8000

# ---------- Run API ----------
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
