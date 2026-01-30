```markdown
# Face Recognition with ArcFace ONNX and 5-Point Alignment

**Educational reproduction** of the book *Face Recognition with ArcFace ONNX and 5-Point Alignment* by Gabriel Baziramwabo (Rwanda Coding Academy / Benax Technologies).

This is a **CPU-only**, laptop-friendly, modular face recognition system built for clarity and debugging. Every stage (camera → detection → 5-point landmarks → alignment → embedding → enrollment → recognition) can be tested independently.

## Features
- Haar cascade + MediaPipe FaceMesh for robust 5-point landmark detection
- Geometric 5-point alignment to canonical 112×112 crops (corrects pose/scale)
- ArcFace (ResNet-50, w600k) embeddings via ONNX Runtime (CPU)
- L2-normalized mean embedding per identity
- Cosine-distance matching with adjustable threshold
- Multi-face support in live recognition
- Temporal smoothing & ROI optimization for stable real-time performance

## Prerequisites
- Python 3.9+
- Webcam
- OS: Windows / macOS / Linux

### Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install opencv-python numpy onnxruntime mediapipe==0.10.21
```

## Model Download (Required)
```bash
# From project root
curl -L -o models/embedder_arcface.onnx \
  "https://github.com/yakhyo/facial-analysis/releases/download/v0.0.1/w600k_r50.onnx"
```
(Alternative sources: InsightFace buffalo_l → w600k_r50.onnx)

## Directory Structure
```
face-recognition-arcface-5pt/
├── data/
│   ├── enroll/          # aligned 112×112 crops per identity
│   └── db/              # face_db.npz + face_db.json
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
│   └── haar_5pt.py
└── README.md
```

## How to Run (Validation Pipeline)

Run these scripts **in order** from the project root:

```bash
python -m src.camera          # 1. Camera + FPS
python -m src.detect          # 2. Haar face detection
python -m src.landmarks       # 3. 5-point landmarks
python -m src.align           # 4. 112×112 alignment (press 's' to save debug crops)
python -m src.embed           # 5. ArcFace embedding + visualization
```

## Enrollment (Task 3)
```bash
python -m src.enroll
```
- Enter a person's name
- Capture ≥15 samples per identity (SPACE = manual, `a` = auto mode)
- Press `s` to save → creates aligned crops + updates database
- Repeat for **at least 10 different identities**

## Threshold Evaluation (Task 4)
```bash
python -m src.evaluate
```
- Computes genuine vs impostor cosine-distance distributions
- Suggests threshold for target FAR (default 1%)
- Example output: `Suggested threshold: 0.34`

## Live Recognition
```bash
python -m src.recognize
```
Controls:
- `q` → quit
- `r` → reload database
- `+` / `-` → adjust distance threshold live
- `d` → toggle debug overlay

## How Enrollment Works
1. Capture live aligned 112×112 crops (saved to `data/enroll/<name>/`)
2. Extract ArcFace embedding for each crop
3. Compute **mean embedding** across all samples of the identity
4. L2-normalize the mean vector → stored as template in `data/db/face_db.npz`

## Threshold Used
**0.34** (cosine distance)  
→ Equivalent to cosine similarity ≈ **0.66**

Obtained by running `evaluate.py` after enrolling ≥10 identities with multiple varied samples each. Genuine distances cluster low; impostor distances are much higher.

## Troubleshooting
- Camera not opening → try index 1 or 2 in code
- Model load fails → confirm `embedder_arcface.onnx` exists in `models/`
- Poor detection → improve lighting, face frontal, minSize=(70,70)
- "No aligned crops" in evaluate → run enrollment and press `s`

## References
- Book: https://www.researchgate.net/publication/399996476_Face_Recognition_with_ArcFace_ONNX_and_5-Point_Alignment
- ArcFace: Deng et al., CVPR 2019
- InsightFace buffalo_l model

**Submitted by:** MANZI Prince Babou 
**Date:** January 23, 2026
```