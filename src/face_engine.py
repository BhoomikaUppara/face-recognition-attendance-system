import cv2
import numpy as np

from src import config


class FaceEngine:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(config.DETECTOR_MODEL), "", (320, 320),
            config.DETECT_SCORE_THRESHOLD,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(config.RECOGNIZER_MODEL), ""
        )

    def detect(self, frame):
        """Return array of faces (each row = one face) or empty list."""
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces if faces is not None else []

    def embed(self, frame, face):
        """Convert one detected face into a 128-number fingerprint."""
        aligned = self.recognizer.alignCrop(frame, face)
        feature = self.recognizer.feature(aligned)
        return feature.flatten()

    @staticmethod
    def similarity(a, b):
        """Cosine similarity between two fingerprints (-1 to 1)."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def identify(self, embedding, known):
        """known = {name: [embeddings]}. Returns (best_name, best_score)."""
        best_name, best_score = "Unknown", -1.0
        for name, vectors in known.items():
            for v in vectors:
                score = self.similarity(embedding, v)
                if score > best_score:
                    best_name, best_score = name, score
        if best_score < config.MATCH_THRESHOLD:
            return "Unknown", best_score
        return best_name, best_score