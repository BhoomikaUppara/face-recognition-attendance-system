from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
FACES_DIR = DATA_DIR / "faces"          # registered face images
EMBEDDINGS_FILE = DATA_DIR / "embeddings.npz"
ATTENDANCE_FILE = DATA_DIR / "attendance.csv"

DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

CAMERA_INDEX = 0
DETECT_SCORE_THRESHOLD = 0.8   # face detect confidence
MATCH_THRESHOLD = 0.363        # cosine similarity: higher = same person (SFace default)
SAMPLES_PER_PERSON = 5         # photos taken while registering