# Face Recognition Attendance
Webcam -> YuNet (detect) -> SFace (embedding) -> cosine match -> daily CSV.

## Setup (Python 3.9-3.12)
Windows (PowerShell):

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python download_models.py
    .venv\Scripts\python attendance.py enroll "Student Name" 4XX00XX000
    .venv\Scripts\python attendance.py run

macOS: use `python3 -m venv .venv`, then `.venv/bin/python` in the same commands.
Allow camera access for your terminal if asked.

Sheets are saved as attendance/YYYY-MM-DD.csv (opens in Excel).

## Limitations
- No anti-spoofing: a photo of a student can be accepted.
- Accuracy depends on lighting and angle. Tune THRESHOLD in attendance.py.
- Face data is sensitive: enroll only with consent, keep data/ private,
  and remove people with `attendance.py delete USN`.
# FaceAttendance
