# Face Recognition Attendance Management System

A local-first attendance dashboard for small educational settings. Administrators can register
students with consent, recognize registered faces from a webcam, record one check-in per student
per day, review attendance, and export CSV reports.

> **Important:** Face recognition is probabilistic and can make false matches or miss a student.
> This project is a learning/portfolio prototype, not a high-stakes identity-verification system.
> Provide a manual attendance alternative and review important records.

## Problem statement and objectives

Manual attendance can be slow and difficult to reconcile. This application demonstrates how a
local computer-vision workflow can support attendance while keeping student records on the
administrator's device. The objectives are to:

- Detect faces with OpenCV YuNet and create identity embeddings with OpenCV SFace.
- Require administrator authentication and informed consent before collecting face data.
- Encrypt face embeddings at rest and avoid saving the registration camera images.
- Enforce one attendance record per student and calendar day in SQLite.
- Provide student management, filtered records, daily/monthly reports, and CSV downloads.
- Explain the accuracy and presentation-attack limitations instead of implying perfect recognition.

## Technologies

- Python 3.13
- OpenCV 5 (YuNet detection and SFace face embeddings)
- NumPy and Pandas
- Streamlit
- SQLite
- `cryptography` Fernet encryption
- Python `unittest`

The face models are from [OpenCV Zoo](https://github.com/opencv/opencv_zoo): YuNet (MIT) and SFace
(Apache-2.0). Model files are downloaded into the ignored `models/` folder the first time a
recognition or registration operation is used. A network connection is needed for that first
download. Camera images and face embeddings are not sent to the model host.

## Features

- **Administrator access:** First-run setup creates a random encryption key and a salted PBKDF2
  password hash. No default password is shipped.
- **Student registration:** Validates the ID, name, department, and year; requires consent; checks
  image size, sharpness, lighting, and single-face framing; prompts for front/left/right views.
- **Face recognition:** Live local webcam processing identifies known students by comparing SFace
  embeddings with an adjustable cosine-similarity threshold. Other faces are shown as
  **Unknown Person**.
- **Attendance:** A recognized student must remain a consistent match across several changing
  camera frames. SQLite's unique constraint prevents a second daily record.
- **Dashboard:** Present/absent totals, attendance rate, recent records, and 14-day charts.
- **Records and reports:** Filter by date and student; view daily and monthly summaries, attendance
  percentages, and download UTF-8 CSV files.
- **Privacy controls:** Delete a student and cascading biometric/attendance records. Local
  databases, model files, reports, and administrator secrets are excluded from Git.
- **Settings:** Adjust recognition threshold and camera index.

### Limitations and safeguards

The frame-consistency check requires several matching frames and rejects an unchanged frozen image
stream. It is only a basic friction against simple still-image presentation; a replayed video or a
more advanced presentation attack can pass. It is **not** reliable liveness verification, and the
application does not use a blink check as proof of liveness.

Recognition quality depends on camera, lighting, pose, and the enrollment images. A threshold
trades false matches against missed matches and must be calibrated for the intended environment.
It is not a probability that the person is who the system says they are. Administrators should
provide a manual attendance alternative and review important records. Enrollment is consent-gated,
but consent, lawful use, retention periods, access control, and deletion must still be managed by
the institution.

## Project structure

```text
face_recognition_attendance/
├── app.py                       # Streamlit entry point
├── dashboard.py                 # Login, pages, webcam workflows, UI
├── database.py                  # SQLite schema and encrypted templates
├── registration.py              # Input validation and consent gate
├── face_recognition.py          # YuNet/SFace detection and matching
├── attendance.py                # Check-ins, reports, summaries, CSV
├── config.py                    # Local secrets, settings, admin setup
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/                     # Local SQLite database/settings (ignored)
├── models/                      # Downloaded ONNX models (ignored)
├── attendance_reports/          # Optional local report output (ignored)
├── assets/
└── tests/
    └── test_system.py
```

## Installation

Install Python 3.13 and Git. In PowerShell, from the project directory:

```powershell
cd D:\project1\face_recognition_attendance
python --version
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

OpenCV 5 wheels and its `FaceDetectorYN`/`FaceRecognizerSF` APIs are required for the selected
dynamic YuNet model. The project does not use the unmaintained `face_recognition`/dlib package.

## First run and launch

Create the first administrator interactively; the password is not echoed or saved in plaintext:

```powershell
cd D:\project1\face_recognition_attendance
.\venv\Scripts\Activate.ps1
python config.py --init-admin
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://127.0.0.1:8501`). The server is bound
to loopback by default. Do not expose it directly to the internet or a shared network.

The first time a face registration/recognition page is used, the app downloads the YuNet and SFace
ONNX files from OpenCV Zoo into `models/`. If automatic download is blocked, download the
corresponding files from the OpenCV Zoo model pages into that folder using the model names shown in
`face_recognition.py`, then restart the app.

The webcam is opened by the Python process running Streamlit, so run the app on the computer
physically connected to the camera. Browser-based webcam permission alone is not sufficient for a
remote Streamlit server.

## Tests

The independent database/report tests use Python's standard-library test runner and need no webcam
or downloaded models:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Screenshots

Add screenshots of the dashboard, student registration, live recognition, and reports here after
running with consented test data. Avoid publishing real student faces, embeddings, or attendance.

## Future enhancements

- Independent, consented evaluation of false-match and false-reject rates across devices and
  lighting conditions.
- Institutional role-based access, audit logging, retention controls, and a documented manual
  appeal process.
- Configurable academic calendar/scheduled days for more meaningful attendance percentages.
- Optional supervisor review before finalizing check-ins.
- Deployment only after a privacy, security, and legal review appropriate to the jurisdiction.
