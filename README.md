# Deep Learning-Based Traffic Sign Recognition and Robustness Evaluation System

A final-year engineering project for traffic sign classification on the **German Traffic Sign Recognition Benchmark (GTSRB)** using **PyTorch**, paired with **Grad-CAM** visual explainability, **image perturbation robustness analysis**, a **FastAPI** backend with **MongoDB** prediction history persistence, and a **React + Vite** web interface.

---

## Architecture Overview

The system is intentionally decoupled into independent layers so the machine learning core can be developed, trained, evaluated, and tested without depending on the web backend or frontend:

```
┌───────────────────────────┐        HTTP / JSON         ┌──────────────────────────────────┐
│    Frontend (React+Vite)  │ ◄────────────────────────► │       Backend (FastAPI)          │
│    frontend/ (planned)    │                            │       backend/app/               │
└───────────────────────────┘                            │  ┌────────────┐  ┌────────────┐  │
                                                         │  │ api/       │  │ db/        │  │
                                                         │  │ schemas/   │  │ (MongoDB)  │  │
                                                         │  └─────┬──────┘  └────────────┘  │
                                                         │        │ services/               │
                                                         └────────┼─────────────────────────┘
                                                                  │ Python package import
                                                                  ▼
                                                         ┌──────────────────────────────────┐
                                                         │      ML Core (PyTorch)           │
                                                         │      ml/ (independent)           │
                                                         │                                  │
                                                         │  • preprocessing/                │
                                                         │  • models/                       │
                                                         │  • training/                     │
                                                         │  • inference/                    │
                                                         │  • explainability/ (Grad-CAM)    │
                                                         │  • evaluation/ (Perturbations)   │
                                                         └──────────────────────────────────┘
```

### Core Components

- **ML Core (`ml/`)**: Pure Python + PyTorch modules with zero dependency on FastAPI or React.
  - `preprocessing/`: GTSRB loading, train/validation/test splits, resizing, and normalization.
  - `models/`: PyTorch neural network architectures for 43-class traffic sign classification.
  - `training/`: Training loops, loss/optimizer configuration, learning-rate scheduling, and checkpoint saving.
  - `inference/`: Standalone prediction pipeline loading saved `.pt`/`.pth` checkpoints.
  - `explainability/`: Grad-CAM activation hook extraction and heatmap overlay generation.
  - `evaluation/`: Standard classification metrics (accuracy, precision, recall, F1, confusion matrix) and robustness evaluation under controlled image perturbations (e.g., Gaussian noise, blur, brightness/contrast shifts, occlusion, rotation).
- **Backend (`backend/`)**: FastAPI service exposing REST endpoints for inference, Grad-CAM explanations, robustness testing, and MongoDB-backed prediction history.
- **Frontend (`frontend/`)**: Reserved for the React + Vite single-page application (to be scaffolded in a later phase).
- **Data & Artifacts (`data/`, `artifacts/`)**: Gitignored storage locations for raw/processed GTSRB datasets, model checkpoints, and generated evaluation reports.

---

## Folder Structure

```text
traffic-sign-recognition/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── artifacts/
│   ├── checkpoints/         # Saved PyTorch model weights
│   └── reports/             # Evaluation metrics & robustness plots
├── backend/
│   └── app/
│       ├── api/             # FastAPI route handlers
│       ├── core/            # App settings, configuration, CORS
│       ├── db/              # MongoDB client & prediction history repository
│       ├── schemas/         # Pydantic request/response schemas
│       └── services/        # Service layer bridging FastAPI to `ml`
├── data/
│   ├── processed/           # Preprocessed splits and metadata
│   └── raw/                 # Raw GTSRB dataset directory
├── frontend/                # Reserved for React + Vite frontend
├── ml/
│   ├── evaluation/          # Standard metrics & perturbation robustness tests
│   ├── explainability/      # Grad-CAM heatmap generation
│   ├── inference/           # Standalone model inference
│   ├── models/              # PyTorch model definitions
│   ├── preprocessing/       # Dataset transforms & loaders
│   └── training/            # Training pipeline & checkpointing
└── tests/                   # Automated tests for ML and backend
```

---

## Environment Setup (Initial Step)

1. **Create and activate a Python virtual environment** (on Windows, use the `py` launcher if `python` is not mapped):
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install Python dependencies**:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(If you have an NVIDIA GPU with CUDA, install the matching CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) before or instead of the default PyTorch wheel.)*
3. **Configure environment variables**:
   ```powershell
   Copy-Item .env.example .env
   ```

---

## Planned Development Phases

1. **Phase 1 — Project Setup & Architecture** *(Current)*
2. **Phase 2 — Dataset Ingestion & Preprocessing (`ml/preprocessing/`)**
3. **Phase 3 — Model Architecture & Training Pipeline (`ml/models/`, `ml/training/`)**
4. **Phase 4 — Inference, Grad-CAM & Perturbation Robustness (`ml/inference/`, `ml/explainability/`, `ml/evaluation/`)**
5. **Phase 5 — FastAPI Backend & MongoDB History (`backend/`)**
6. **Phase 6 — React + Vite Frontend (`frontend/`)**
7. **Phase 7 — End-to-End Testing & Documentation**
