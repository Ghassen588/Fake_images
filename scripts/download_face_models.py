"""Download the face-search models (OpenCV model zoo: YuNet, SFace) into models/face/.

    python scripts/download_face_models.py

Their presence turns face search on. Face embeddings are biometric data: check your legal
basis first. Delete models/face/ to turn it off again.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
FILES = {
    "yunet.onnx": ("face_detection_yunet/face_detection_yunet_2023mar.onnx",
                   "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "sface.onnx": ("face_recognition_sface/face_recognition_sface_2021dec.onnx",
                   "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


def main() -> int:
    folder = Path(__file__).resolve().parents[1] / "models" / "face"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (path, digest) in FILES.items():
        target = folder / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            print(f"{name}: already there")
            continue
        data = urllib.request.urlopen(BASE + path, timeout=120).read()
        if hashlib.sha256(data).hexdigest() != digest:
            print(f"{name}: wrong checksum, not saved", file=sys.stderr)
            return 1
        target.write_bytes(data)
        print(f"{name}: saved ({len(data) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
