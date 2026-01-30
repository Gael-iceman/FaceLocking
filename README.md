# FaceLocking

**Educational reproduction and extension** of the book *Face Recognition with ArcFace ONNX and 5-Point Alignment* 

This project extends the base face recognition system to implement a "Face Locking" feature. It recognizes a specific enrolled identity, locks onto it for stable tracking (tolerating brief failures), detects simple actions like movements, blinks, and smiles/laughs, and records a timeline of these actions in a timestamped history file. The system remains CPU-only, modular, and explainable, without retraining models or breaking the original recognition pipeline.

## Features
- **Manual Identity Selection:** Hardcoded to track one enrolled identity (e.g., "Babou").
- **Face Locking:** Confidently recognizes the target and locks (red box indicator), ignoring other faces.
- **Stable Tracking:** Uses bbox centroid for continuity; timeout (10 frames) for release if face disappears.
- **Action Detection:** While locked, detects:
  - Face moved left/right (nose tip delta >20 pixels).
  - Eye blink (average EAR <0.2 from eye landmarks).
  - Smile (MAR >0.35 from mouth landmarks, with debounce and distinction: smile <0.6).
- **Action History Recording:** Logs to `data/history/<name>_history_<YYYYMMDDHHMMSS>.txt` with timestamp, type, and description.
- **Visual Feedback:** Red "LOCKED" text/box; normal green for unlocked faces.

## Prerequisites
- Python 3.11+
- Webcam
- OS: Windows / macOS / Linux (tested on Windows)

### Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install opencv-python numpy onnxruntime mediapipe==0.10.21
```

## Model Download (Required)
Download `embedder_arcface.onnx` (ArcFace ResNet-50 w600k_r50):
```bash
curl -L -o models/embedder_arcface.onnx "https://github.com/yakhyo/facial-analysis/releases/download/v0.0.1/w600k_r50.onnx"
```
(Alternative: InsightFace buffalo_l model.)

## Directory Structure
```
FaceLocking/
├── data/
│   ├── enroll/          # Aligned crops per identity (from base project)
│   ├── db/              # face_db.npz + face_db.json
│   └── history/         # Action logs (*.txt)
├── models/
│   └── embedder_arcface.onnx   # ← excluded from git
├── src/
│   ├── camera.py
│   ├── detect.py
│   ├── landmarks.py
│   ├── align.py
│   ├── embed.py
│   ├── enroll.py
│   ├── evaluate.py
│   ├── recognize.py
│   ├── haar_5pt.py
│   └── face_locking.py  # New: Locking + tracking + actions
└── README.md
```

## How to Run
1. Enroll identities (if needed): `python src/enroll.py` (enter name, capture samples, 's' to save).
2. Set target in `src/face_locking.py`: Change `TARGET_IDENTITY = "Babou"` to your enrolled name.
3. Run: `python src/face_locking.py`
   - Controls: 'q' quit, 'r' reload DB.
   - When target appears: Locks (red box), detects actions, logs to file.
   - Test: Move head, blink, smile—check console and history file.

## How Face Locking Works
Face locking extends the base recognition pipeline (camera → Haar detection → 5-point MediaPipe landmarks → alignment to 112x112 → ArcFace embedding → cosine distance matching).

1. **Initialization:** Loads enrolled database (`data/db/face_db.npz`). Scans for the hardcoded target identity (e.g., "Babou").
2. **Recognition Phase:** In unlocked mode, detects multi-faces, aligns/embeds each, matches against DB. If target matches (dist < 0.61), locks to that face's bbox/kps.
3. **Locking:** Sets `locked_face` to the matched FaceDet. Displays red box and "LOCKED: <name>" text. Ignores other faces while locked.
4. **Stable Tracking:** 
   - Tracks locked face's centroid ((x1+x2)/2, (y1+y2)/2).
   - On each frame, finds closest detected face to previous centroid.
   - Re-verifies identity; tolerates brief failures (up to 10 frames) using previous position.
   - Releases lock if missing >10 frames (e.g., face leaves frame).
5. **Action Detection (While Locked):** Runs full MediaPipe FaceMesh (468 points) on locked ROI:
   - **Move Left/Right:** Delta in nose tip x-coord >20 pixels (positive=right, negative=left).
   - **Eye Blink:** Average Eye Aspect Ratio (EAR) from 6 left/right eye landmarks <0.2 (vertical/horizontal distances).
   - **Smile/Laugh:** Mouth Aspect Ratio (MAR) from 12 mouth landmarks >0.35 (avg vertical/horizontal); debounced (2 consecutive frames); "smile" if <0.6, "laugh" if >0.6.
6. **Unlock:** On release, closes history file and resumes normal recognition.

This ensures continuity ("tolerate brief recognition failures") and focus ("do not jump to other faces"), as per assignment.

## Which Actions Are Detected
- **Face Moved Left/Right:** Based on nose tip (index 1) x-delta from previous frame. Threshold: ±20 pixels. Description: "Delta x: <value>".
- **Eye Blink:** Average EAR from left/right eye landmarks (6 points each). Threshold: <0.2 (indicates closed eyes). Description: "EAR: <value>".
- **Smile or Laugh:** MAR from expanded mouth landmarks (12 points: corners + lips). Threshold: >0.35 (subtle smile); >0.6 for laugh. Debounced to avoid noise. Description: "MAR: <value>".

Detection is simple/geometry-based (no retraining), explainable, and runs only while locked to ensure actions tie to the target identity. Accuracy is "good enough" for education—tune thresholds if needed.

## How History Files Are Named and Stored
- **Naming Format:** `<face>_history_<timestamp>.txt` (mandatory, e.g., "babou_history_20260130100000.txt").
  - `<face>`: Lowercase target name.
  - `<timestamp>`: YYYYMMDDHHMMSS from lock start.
- **Location:** `data/history/` (auto-created).
- **Content:** Each line: "<YYYY-MM-DD HH:MM:SS> - <action_type> - <description>".
  - Starts with "lock started - Face locked".
  - Appends on actions (no duplicates via thresholds/debounce).
  - Closes on unlock (no explicit "lock ended"—implied by file end).

Example from log:
```
2026-01-30 08:37:58 - lock started - Face locked
2026-01-30 08:37:59 - eye blink - EAR: 0.18
2026-01-30 08:38:00 - moved right - Delta x: 22.4
...
```

## Troubleshooting
- No lock: Ensure target enrolled, threshold reasonable (0.61 from evaluate.py).
- No actions: Check lighting/pose; tune thresholds (e.g., MAR=0.3 if smiles too subtle).
- Multi-face issues: Script prioritizes target/closest—test with distractions.
- Camera: Change index in code if needed.

## References
- Base Book: https://www.researchgate.net/publication/399996476_Face_Recognition_with_ArcFace_ONNX_and_5-Point_Alignment
- ArcFace: Deng et al., CVPR 2019
- MediaPipe: Google (for landmarks/actions)
