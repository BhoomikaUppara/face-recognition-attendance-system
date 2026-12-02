# Face Recognition Attendance System

A real-time attendance system built with Python and OpenCV. It recognizes registered people through a webcam, marks attendance automatically in a CSV file and generates a daily present/absent report.

## Features
- Register people using the webcam (5 face samples each)
- Real-time face detection and recognition
- Automatic attendance marking (once per person per day)
- Daily report showing who is present and who is absent
- Face data stays local and is never uploaded to Git

## Tech Stack
- Python 3.14
- OpenCV (YuNet face detector + SFace face recognizer)
- NumPy, Pandas

## How It Works
1. YuNet detects faces in each camera frame.
2. SFace converts each face into a 128-number embedding (a numeric fingerprint).
3. Cosine similarity compares it with the registered embeddings.
4. If the score is above the threshold (0.363), the person is marked present in `data/attendance.csv`.

## Screenshots
![Live recognition](docs/recognition.png)
![Attendance report](docs/report.png)

## Project Structure
- `src/config.py`: settings (paths, thresholds)
- `src/face_engine.py`: detect, embed and identify faces
- `src/register_faces.py`: register a new person
- `src/main.py`: live attendance
- `scripts/download_models.py`: downloads the ONNX models
- `scripts/test_camera.py`: webcam test
- `scripts/test_detect.py`: face detection test
- `scripts/report.py`: present/absent report
- `models/`: ONNX models (not in Git)
- `data/`: embeddings and attendance.csv (not in Git)
- `docs/`: screenshots
- `run_attendance.bat`: one-click launcher for live attendance (Windows)

## Setup
```
python -m venv $env:USERPROFILE\venvs\face-attendance
& "$env:USERPROFILE\venvs\face-attendance\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
python scripts\download_models.py
```

After setup, double-click `run_attendance.bat` to start attendance.

To use `run_attendance.bat`, the virtual environment must be at
`%USERPROFILE%\venvs\face-attendance`. Edit the path inside the file if yours is different.

Tested on Windows 11 with Python 3.14.

## Usage
1. Register a person (the person must be in front of the camera):
   `python src\register_faces.py`
2. Start attendance (click on the window, press `q` to quit):
   `python src\main.py`
3. View the report:
   `python scripts\report.py` or `python scripts\report.py 2026-12-01`

## Notes
- Each person is marked once per day.
- Register each person with good lighting, slightly turning the head between samples.
- Tune `MATCH_THRESHOLD` in `src/config.py` if you get false matches.

## Troubleshooting
- **"running scripts is disabled" when activating the venv:** run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.
- **"DLL load failed ... Application Control policy has blocked this file":** create the virtual environment outside synced folders such as OneDrive (for example in `C:\Users\<name>\venvs\`).
- **Camera does not open:** close other apps that use the webcam (Zoom, Teams).

## Privacy
Face embeddings and attendance records are stored locally in `data/` and are excluded from the repository. Register only people who have given consent.

## Future Improvements
- Liveness detection to block photo spoofing
- Store attendance in a database instead of CSV
- Web dashboard for attendance analytics