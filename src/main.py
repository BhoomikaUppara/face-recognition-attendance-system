import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from src import config
from src.face_engine import FaceEngine
from src.register_faces import load_known


def already_marked(name, date_str):
    if not config.ATTENDANCE_FILE.exists():
        return False
    with open(config.ATTENDANCE_FILE, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0] == name and row[1] == date_str:
                return True
    return False


def mark_attendance(name):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    if already_marked(name, date_str):
        return False
    config.DATA_DIR.mkdir(exist_ok=True)
    new_file = not config.ATTENDANCE_FILE.exists()
    with open(config.ATTENDANCE_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["name", "date", "time"])
        writer.writerow([name, date_str, time_str])
    return True


def main():
    known = load_known()
    if not known:
        raise SystemExit("No registered faces. Run: python src\\register_faces.py")

    engine = FaceEngine()
    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("Camera could not be opened")

    print("Attendance running. Click on the window, press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        for face in engine.detect(frame):
            x, y, w, h = face[:4].astype(int)
            name, score = engine.identify(engine.embed(frame, face), known)
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name} {score:.2f}", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if name != "Unknown" and mark_attendance(name):
                print(f"Marked present: {name}")

        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()