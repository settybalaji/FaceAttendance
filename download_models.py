"""Download the two OpenCV Zoo face models into ./models (run once)."""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
FILES = ["face_detection_yunet/face_detection_yunet_2023mar.onnx",
         "face_recognition_sface/face_recognition_sface_2021dec.onnx"]

Path("models").mkdir(exist_ok=True)
for f in FILES:
    out = Path("models") / f.split("/")[-1]
    if out.exists() and out.stat().st_size > 100_000:
        print("Already have", out.name)
        continue
    print("Downloading", out.name, "...")
    tmp = out.with_suffix(".part")
    urlretrieve(BASE + f, tmp)
    tmp.replace(out)
print("Done.")
