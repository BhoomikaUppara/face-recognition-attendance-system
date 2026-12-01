import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from src import config
from src.face_engine import FaceEngine


def load_known():
    if not config.EMBEDDINGS_FILE.exists():
        return {}
    data = np.load(config.EMBEDDINGS_FILE, allow_pickle=False)
    return {name: list(data[name]) for name in data.files}


def save_known(known):
    config.DATA_DIR.mkdir(exist_ok=True)
    np.savez(config.EMBEDDINGS_FILE, **{k: np.array(v) for k, v in known.items()})


def main():
    name = input("Enter person name: ").strip()
    if not name:
        raise SystemExit("Name cannot be empty")

    engine = FaceEngine()
    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("Camera could not be opened")

    samples = []
    last_capture = 0.0
    print("Look at the camera. Click on the window. Press q to cancel.")

    while len(samples) < config.SAMPLES_PER_PERSON:
        ok, frame = cap.read()
        if not ok:
            break

        faces = engine.detect(frame)
        display = frame.copy()
        for face in faces:
            x, y, w, h = face[:4].astype(int)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # capture only when exactly one face is visible, 1 second apart
        if len(faces) == 1 and time.time() - last_capture > 1.0:
            samples.append(engine.embed(frame, faces[0]))
            last_capture = time.time()
            print(f"Captured {len(samples)}/{config.SAMPLES_PER_PERSON}")

        cv2.putText(display, f"{name}: {len(samples)}/{config.SAMPLES_PER_PERSON}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("Register face", display)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(samples) < config.SAMPLES_PER_PERSON:
        raise SystemExit("Registration cancelled, nothing saved")

    known = load_known()
    known[name] = samples
    save_known(known)
    print(f"Saved {name}. Total registered people: {len(known)}")


if __name__ == "__main__":
    main()