# Face Recognition Attendance System

A simple attendance system that uses your webcam to recognize faces and mark attendance automatically in a CSV file.

## Features
- Register people using the webcam (5 face samples each)
- Real-time face detection and recognition
- Automatic attendance marking (once per person per day)
- Daily report showing who is present and who is absent
- Face data stays local (not uploaded to Git)

## Tech Stack
- Python 3.14
- OpenCV (YuNet face detector + SFace face recognizer)
- NumPy, Pandas

## Project Structure
- `src/config.py`: settings (paths, thresholds)
- `src/face_engine.py`: detect, embed, identify faces
- `src/register_faces.py`: register a new person
- `src/main.py`: live attendance
- `scripts/download_models.py`: downloads ONNX models
- `scripts/test_camera.py`: webcam test
- `scripts/test_detect.py`: face detection test
- `scripts/report.py`: present/absent report
- `models/`: ONNX models (not in Git)
- `data/`: embeddings and attendance.csv (not in Git)

## Setup
    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python scripts\download_models.py

## Usage
1. Register a person (the person must be in front of the camera):
   `python src\register_faces.py`
2. Start attendance (click on the window, press `q` to quit):
   `python src\main.py`
3. View report:
   `python scripts\report.py` or `python scripts\report.py 2026-12-01`

## How it works
1. YuNet detects faces in each camera frame.
2. SFace converts each face into a 128-number embedding (fingerprint).
3. Cosine similarity compares it with registered embeddings.
4. If the score is above the threshold (0.363), the person is marked present in `data/attendance.csv`.

## Notes
- Each person is marked once per day.
- Register each person with good lighting, slightly turning the head between samples.
- Tune `MATCH_THRESHOLD` in `src/config.py` if you get false matches.