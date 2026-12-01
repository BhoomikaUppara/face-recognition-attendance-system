import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODELS = {
    "face_detection_yunet_2023mar.onnx": {
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "urls": [
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
    },
    "face_recognition_sface_2021dec.onnx": {
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "urls": [
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        ],
    },
}


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response, open(dest, "wb") as out:
        while True:
            chunk = response.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    for name, info in MODELS.items():
        dest = MODELS_DIR / name
        if dest.exists() and sha256sum(dest) == info["sha256"]:
            print(f"[skip] {name} already downloaded")
            continue
        for url in info["urls"]:
            try:
                print(f"[download] {name}")
                download(url, dest)
                break
            except Exception as exc:
                print(f"  failed: {exc}")
        else:
            print(f"[error] could not download {name}")
            return 1
        if sha256sum(dest) == info["sha256"]:
            print(f"[ok] {name} verified")
        else:
            print(f"[warning] checksum mismatch for {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())