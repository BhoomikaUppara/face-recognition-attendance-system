import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from src.face_engine import FaceEngine

engine = FaceEngine()
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Camera could not be opened")

print("Click on the window, press q to quit.")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    for face in engine.detect(frame):
        x, y, w, h = face[:4].astype(int)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow("Face detect test", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()