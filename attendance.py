"""Face recognition attendance.
  python attendance.py enroll "Name" USN
  python attendance.py run
  python attendance.py delete USN
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DB = Path("data/faces.npz")
OUT = Path("attendance")
THRESHOLD = 0.40   # cosine similarity; raise if strangers get matched
NEEDED = 10        # consecutive matching frames before marking


def load_db():
    if not DB.exists():
        return {}
    with np.load(DB) as z:
        return {k: z[k] for k in z.files}


def save_db(db):
    DB.parent.mkdir(exist_ok=True)
    np.savez(DB, **db)


def best_match(feature, db):
    """Return (key, score); key is None if no one is above THRESHOLD."""
    f = feature / np.linalg.norm(feature)
    best, score = None, -1.0
    for key, samples in db.items():
        s = float(np.max(samples @ f))
        if s > score:
            best, score = key, s
    return (best if score >= THRESHOLD else None), score


def mark(key, path):
    """Add one row per student per file. Returns True if newly added."""
    usn, name = key.split("|", 1)
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    if not new:
        with path.open(newline="", encoding="utf-8") as fh:
            if any(row and row[0] == usn for row in csv.reader(fh)):
                return False
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["USN", "Name", "Time"])
        w.writerow([usn, name, datetime.now().strftime("%H:%M:%S")])
    return True


def load_models():
    d = Path("models/face_detection_yunet_2023mar.onnx")
    r = Path("models/face_recognition_sface_2021dec.onnx")
    if not (d.exists() and r.exists()):
        sys.exit("Models missing. Run: python download_models.py")
    return (cv2.FaceDetectorYN.create(str(d), "", (320, 320), 0.85),
            cv2.FaceRecognizerSF.create(str(r), ""))


def frames():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        sys.exit("Cannot open webcam. Close other apps and check permissions.")
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            yield frame
    finally:
        cam.release()
        cv2.destroyAllWindows()


def faces_in(frame, detector):
    detector.setInputSize((frame.shape[1], frame.shape[0]))
    _, faces = detector.detect(frame)
    return [] if faces is None else faces


def embed(frame, face, recog):
    f = recog.feature(recog.alignCrop(frame, face)).flatten()
    return f / np.linalg.norm(f)


def draw(frame, face, text, color):
    x, y, w, h = face[:4].astype(int)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, text, (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def enroll(name, usn):
    if "|" in name + usn:
        sys.exit("Name and USN cannot contain |")
    if input(f"Has {name} agreed to have face data stored? (y/n) ").lower() != "y":
        sys.exit("Not enrolled.")
    detector, recog = load_models()
    samples = []
    print("SPACE = capture (5 shots, vary angle slightly), Q = cancel")
    for frame in frames():
        faces = faces_in(frame, detector)
        view = frame.copy()
        for face in faces:
            draw(view, face, f"{len(samples)}/5", (0, 255, 255))
        cv2.imshow("Enroll", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and len(faces) == 1:
            samples.append(embed(frame, faces[0], recog))
        if len(samples) == 5:
            db = {k: v for k, v in load_db().items()
                  if k.split("|")[0] != usn}
            db[f"{usn}|{name}"] = np.array(samples)
            save_db(db)
            print("Enrolled", name)
            return
    print("Cancelled.")


def run():
    db = load_db()
    if not db:
        sys.exit("Nobody enrolled yet.")
    detector, recog = load_models()
    path = OUT / f"{datetime.now():%Y-%m-%d}.csv"
    streak = {}
    print("Press Q to stop.")
    for frame in frames():
        seen = set()
        for face in faces_in(frame, detector):
            key, score = best_match(embed(frame, face, recog), db)
            if key:
                seen.add(key)
                draw(frame, face, f"{key.split('|')[1]} {score:.2f}", (0, 255, 0))
            else:
                draw(frame, face, "Unknown", (0, 0, 255))
        streak = {k: streak.get(k, 0) + 1 for k in seen}
        for k, n in streak.items():
            if n == NEEDED and mark(k, path):
                print("Marked", k.replace("|", " "))
        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    print("Sheet:", path if path.exists() else "no one marked")


def delete(usn):
    db = load_db()
    kept = {k: v for k, v in db.items() if k.split("|")[0] != usn}
    save_db(kept)
    print("Deleted" if len(kept) < len(db) else "USN not found")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "enroll":
        enroll(a[1], a[2])
    elif a == ["run"]:
        run()
    elif len(a) == 2 and a[0] == "delete":
        delete(a[1])
    else:
        print(__doc__)
