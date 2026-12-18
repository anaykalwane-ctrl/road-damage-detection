---
title: Road Damage Detector
emoji: 🚧
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Road Damage Detection (potholes + cracks)

YOLOv8 segmentation model + FastAPI backend + phone-browser camera app + map dashboard.

## Layout
| Folder | Stage |
|---|---|
| `data/raw`, `data/processed` | 2–3 datasets (not committed) |
| `scripts/` | dataset download / conversion / split |
| `training/` | 4–5 training + evaluation |
| `models/` | trained weights (`best.pt`, not committed) |
| `backend/` | 6, 8 FastAPI + SQLite |
| `mobile/` | 7 phone-browser camera + GPS page |
| `dashboard/` | 9 map dashboard |

## Setup (Windows)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```
