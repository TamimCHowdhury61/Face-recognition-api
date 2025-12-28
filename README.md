🚀 Enterprise Face Recognition API (MediaPipe + FastAPI)

A production-grade face recognition backend built using MediaPipe, FastAPI, JWT authentication, and SQLite.
Supports single & batch image recognition, secure face registration, and multi-face detection.

This project demonstrates real-world ML + backend integration, suitable for CVs, internships, startups, and final-year projects.

✨ Features

🔐 JWT Authentication (OAuth2)

🧠 MediaPipe Face Landmarker embeddings

👥 Multi-face recognition per image

📦 Batch image recognition API

🗄️ SQLite-based face embedding storage

⚡ FastAPI + Swagger UI

🐳 Docker-ready

🍏 Apple Silicon (M1/M2) compatible

🏗️ Tech Stack
Layer	Technology
Backend	FastAPI
ML / Vision	MediaPipe Face Landmarker
Database	SQLite
Security	JWT (python-jose), bcrypt
Image Processing	OpenCV, Pillow
Deployment	Docker, Uvicorn
📂 Project Structure
face_recognition_project/
│
├── api.py                  # Main FastAPI application
├── faces.db                # SQLite database (auto-created)
├── face_landmarker.task    # MediaPipe model file
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker build config
└── README.md

⚙️ Setup Instructions
1️⃣ Clone the repository
git clone https://github.com/your-username/face-recognition-api.git
cd face-recognition-api

2️⃣ Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

3️⃣ Install dependencies
pip install fastapi uvicorn
pip install mediapipe opencv-python numpy scipy pillow
pip install python-jose[cryptography]
pip install passlib==1.7.4 bcrypt==3.2.2

4️⃣ Download MediaPipe model
curl -L -o face_landmarker.task \
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

5️⃣ Run the API
uvicorn api:app --reload


Open Swagger UI:

http://127.0.0.1:8000/docs

🔐 Authentication Flow (JWT)
Default demo credentials
Username: admin
Password: admin123

Steps

POST /login

Copy access_token

Click Authorize 🔒 in Swagger

Paste:

Bearer <your_token>


Access protected endpoints

📡 API Endpoints
Method	Endpoint	Description
POST	/login	Get JWT token
GET	/health	Health check
GET	/faces	List registered faces
POST	/register	Register a new face
POST	/recognize	Recognize faces in one image
POST	/recognize-batch	Recognize faces in multiple images
🧪 Example: Face Recognition Response
{
  "faces": [
    {
      "name": "Tamim",
      "similarity": 97.4
    },
    {
      "name": "Unknown",
      "similarity": 12.1
    }
  ]
}

🐳 Docker Support
Build image
docker build -t face-recognition-api .

Run container
docker run -p 8000:8000 face-recognition-api

🎯 Use Cases

Attendance systems

Secure access control

Identity verification services

ML + Backend portfolio project

Research / experimentation

🧠 What This Project Demonstrates

Practical ML deployment

Secure API design

Face embedding comparison

Real-world dependency debugging (bcrypt, JWT)

Production-style backend engineering


For apple silicon recommanded :

| Package              | Reason                              |
| -------------------- | ----------------------------------- |
| `bcrypt==3.2.2`      | Fixes Apple Silicon + passlib crash |
| `passlib==1.7.4`     | Stable with bcrypt                  |
| `mediapipe==0.10.14` | Compatible FaceLandmarker API       |
| `numpy==1.26.4`      | Avoids MediaPipe & SciPy conflicts  |
| `uvicorn==0.40.0`    | Stable reload behavior              |
