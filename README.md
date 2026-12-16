<div align="center">

# ♻️ Real-Time Detection and Counting of Discarded Bottles and Cans

**A YOLO-based computer vision system that detects, classifies and counts discarded PET bottles, aluminium cans and glass bottles from a standard laptop webcam in real time.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26-111F68?logo=ultralytics&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Roboflow](https://img.shields.io/badge/Dataset-Roboflow-6706CE?logo=roboflow&logoColor=white)
![Colab](https://img.shields.io/badge/Train%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)

[Overview](#-overview) •
[Features](#-features) •
[Installation](#️-installation) •
[Usage](#-usage) •
[Training](#️-training-on-google-colab) •
[Evaluation](#-evaluation) •
[Results](#-results) •
[Team](#-team)

</div>

---

## 📌 Overview

This project demonstrates a complete AI pipeline for litter monitoring inside university buildings and in the university yard:

```
Real-world data → annotation → custom dataset → YOLO training → evaluation
→ real-time detection → counting by class → real-world testing
```

Telling the three materials apart supports automated litter monitoring, helps decide where to clean first, and gives an estimate of recyclable waste per material stream. No expensive camera or dedicated GPU is needed for the demo. A regular laptop and webcam (or a phone used as a webcam) is enough.

### Classes

| ID | Class | Description |
|:--:|---|---|
| `0` | `pet_bottle` | Discarded plastic (PET) bottles: transparent, coloured, with or without label/cap, intact or crushed |
| `1` | `aluminium_can` | Discarded aluminium cans: any size or colour, intact, dented or flattened |
| `2` | `glass_bottle` | Discarded glass bottles: transparent, green or brown (broken glass is **not** included) |

> **Annotation rule:** only *discarded* objects are labelled, meaning objects lying or standing on the floor, ground, grass, stairs, benches and similar surfaces. Bottles and cans held in a person's hand are **not** annotated.

---

## ✨ Features

- 🎥 **Live detection** from a laptop webcam, USB camera, phone camera (Iriun, DroidCam, IP Webcam) or video file
- 🟦 **Bounding boxes** with class name and confidence score
- 🔢 **Per-class and total counts** shown in a panel under the video, smoothed over the last frames to avoid flicker
- 🎚️ **Per-class confidence thresholds** (e.g. stricter for cans, looser for PET), adjustable live with `+` / `-`
- ⚡ **FPS counter** on screen
- 📸 **Screenshots**, 📝 **CSV logging** and ⏺️ **video recording** with one key press
- 🧪 **Evaluation script** with per-class precision, recall, mAP and a confusion matrix, plus saved images of every mistake
- ☁️ **Google Colab notebook** for free GPU training, comparing image sizes **640 vs 832**

---

## 🗂️ Project Structure

```
bottles-cans-yolo/
├── detect_webcam.py      # Real-time detection & counting app
├── train.py              # Fine-tunes YOLO for one or more image sizes, saves the training config
├── train_colab.ipynb     # Same training on Google Colab (free GPU)
├── evaluate.py           # Test-set metrics, confusion matrix, error images
├── download_dataset.py   # Downloads the dataset from Roboflow (API or ZIP) and fixes data.yaml
├── check_dataset.py      # Dataset statistics: images per split, objects per class, background images
├── extract_frames.py     # Extracts ~1 frame/s from videos, drops blurry, dark and duplicate frames
├── requirements.txt      # Python dependencies
├── REPORT_TEMPLATE.md    # Template for the project report
├── .env.example          # Template for the Roboflow API key (copy it to .env, never commit .env)
├── .gitignore
├── models/               # Trained weights: best.pt (= 640 model), yolo26n_640_best.pt, yolo26n_832_best.pt
├── reports/              # Dataset statistics, training comparison and test-set evaluation
├── videos/               # Real-world test recordings
└── docs/                 # Images used in this README
```

---

## 🛠️ Installation

Tested on **Windows 10/11** with **VS Code**. Linux and macOS work the same way, except for the venv activation command.

### 1. Prerequisites

- [Python 3.10 or newer](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** during installation.
- [VS Code](https://code.visualstudio.com/) with the **Python** extension (optional but recommended)

### 2. Clone and set up

```bash
git clone https://github.com/StefanieF2004/bottles-cans-yolo.git
cd bottles-cans-yolo

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

> 💡 If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

> 💡 No Git? On the GitHub page click **Code → Download ZIP**, extract it, and open the folder in VS Code.

### 3. Roboflow API key (only needed to download the dataset)

Copy `.env.example` to `.env` and paste your key (Roboflow → **Settings → API Keys**):

```env
ROBOFLOW_API_KEY=your_private_key_here
```

`.env` is listed in `.gitignore`, so the key is never committed.

---

## 🚀 Usage

### Run the real-time app

The trained model is already included in `models/best.pt`, so you can start right away:

```bash
python detect_webcam.py                      # default webcam (0)
python detect_webcam.py --source 1           # another camera, e.g. Iriun Webcam / USB camera
python detect_webcam.py --source video.mp4   # a video file
python detect_webcam.py --source http://192.168.0.5:4747/video   # DroidCam / IP Webcam stream
```

**Using a phone as the camera (Iriun Webcam):** install Iriun on the phone and the PC, connect both to the same Wi-Fi, and start the app with `--source 1` (try `2` or `3` if `1` opens the laptop camera).

### Per-class confidence thresholds

Each class can have its own minimum confidence. The defaults are:

| Class | Default threshold |
|---|:--:|
| `pet_bottle` | 0.85 |
| `aluminium_can` | 0.92 |
| `glass_bottle` | 0.80 |

Change them with `--class-conf`:

```bash
python detect_webcam.py --source 1 --class-conf pet_bottle=0.85,aluminium_can=0.92,glass_bottle=0.8
```

Pressing `+` / `-` while the app runs shifts **all** thresholds by ±0.05. The current values are shown in the bottom-right corner.

### All options

| Option | Default | Description |
|---|---|---|
| `--weights` | `models/best.pt` | Path to the trained model |
| `--source` | `0` | Camera index, video file or `http://` stream URL |
| `--class-conf` | `pet_bottle=0.85,aluminium_can=0.92,glass_bottle=0.8` | Per-class confidence thresholds |
| `--conf` | `0.4` | Threshold for classes not listed in `--class-conf` |
| `--iou` | `0.5` | IoU threshold for non-maximum suppression |
| `--imgsz` | from training | Inference image size |
| `--device` | auto | `cpu` or `0` (GPU) |
| `--smooth` | `5` | Counts are the median of the last N frames (`1` = off) |
| `--log` | off | Start CSV logging immediately |

### Keyboard controls

| Key | Action |
|:--:|---|
| `q` / `Esc` | Quit (releases the camera cleanly) |
| `+` / `-` | Raise / lower all confidence thresholds |
| `s` | Save a screenshot to `screenshots/` |
| `l` | Toggle CSV logging to `logs/` |
| `r` | Toggle video recording to `recordings/` |
| `p` / `Space` | Pause |
| `h` | Show / hide the help line |

---

## 📦 Dataset

The dataset is managed in **Roboflow** and exported in YOLO format.

```bash
# Download through the Roboflow API (key read from .env)
python download_dataset.py --workspace bottles-and-cans --project bottles-and-cans-2 --version 1

# ...or from a ZIP exported from Roboflow (format: YOLOv8 / YOLO11 / YOLO26)
python download_dataset.py --zip path/to/export.zip

# Statistics for the report
python check_dataset.py
```

`download_dataset.py` rewrites `data.yaml` with absolute paths and renumbers the classes to the order `pet_bottle, aluminium_can, glass_bottle`, because Roboflow exports classes in alphabetical order.

**Recommended split:** about 70% train, 20% validation and 10% test. Frames from the same video are kept in the same split where possible, so the test results are not inflated by near-identical images.

Roboflow project `bottles-and-cans-2`, version 1 (from [`reports/dataset_stats.md`](reports/dataset_stats.md)). Numbers of annotated **objects** per class:

| Split | Images | Background images | pet_bottle | aluminium_can | glass_bottle |
|---|:--:|:--:|:--:|:--:|:--:|
| Train | 750 | 81 | 333 | 177 | 168 |
| Validation | 70 | 8 | 30 | 21 | 11 |
| Test | 45 | 5 | 18 | 9 | 13 |
| **Total** | **865** | **94** | **381** | **207** | **192** |

> The train split contains Roboflow augmented copies, which is why it is 87% of the images instead of 70%.

🔗 Dataset: [Roboflow – bottles-and-cans-2 v1](https://app.roboflow.com/bottles-and-cans/bottles-and-cans-2/1)

---

## ☁️ Training on Google Colab

1. Open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** → `train_colab.ipynb`
2. **Runtime → Change runtime type → T4 GPU**
3. Click 🔑 **Secrets** on the left, add `ROBOFLOW_API_KEY` and enable *Notebook access*
4. Run the cells in order. The notebook downloads the dataset, trains at **640** and **832**, evaluates on the test split and downloads `results.zip`
5. Unzip `results.zip` into the project folder so that the weights end up in `models/best.pt`

Local training (an NVIDIA GPU is recommended):

```bash
python train.py --model yolo26n.pt --imgsz 640 832 --epochs 100 --batch 16
```

Each run saves `runs/<name>/training_config.json` (model, image size, epochs, batch size, hardware, dataset version) and the training curves. `reports/training_comparison.md` compares the runs side by side.

---

## 🧪 Evaluation

```bash
python evaluate.py --weights "models/*_best.pt" --conf 0.4
```

The script writes to `reports/eval/`:

- `evaluation_report.md`: precision, recall, mAP50 and mAP50-95 per class and overall
- `confusion_matrix_conf.png`: confusion matrix at the chosen threshold, including a background row and column
- `per_image.csv`: actual, detected, correct, missed, false and misclassified objects for every image
- `errors/`: every test image where the model made a mistake (🟩 correct, 🟥 wrong, 🟦 missed)

---

## 📊 Results

### Training configuration

| | Run 1 | Run 2 |
|---|:--:|:--:|
| Model | YOLO26n (pretrained, fine-tuned) | YOLO26n (pretrained, fine-tuned) |
| Image size | **640** | **832** |
| Epochs | 100 | 100 |
| Batch size | 16 | 16 |
| Hardware | Google Colab, Tesla T4 GPU | Google Colab, Tesla T4 GPU |
| Training time | 35 min | 46 min |
| Ultralytics | 8.4.239 | 8.4.239 |
| Dataset | bottles-and-cans-2 v1 | bottles-and-cans-2 v1 |

### 640 vs 832 on the test split (45 images, 40 objects)

| Model | Precision | Recall | mAP50 | mAP50-95 | Inference (T4) |
|---|:--:|:--:|:--:|:--:|:--:|
| **YOLO26n @ 640** (`best.pt`) | 0.982 | 0.951 | 1.000 | **0.960** | **9.5 ms** |
| YOLO26n @ 832 | 0.983 | 0.976 | 1.000 | 0.944 | 14.0 ms |

The 640 model was chosen as `best.pt`: it has a slightly higher mAP50-95 and is about 1.5× faster, which matters for real-time use on a laptop CPU.

### Per-class metrics, YOLO26n @ 640 (test split)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|:--:|:--:|:--:|:--:|
| pet_bottle | 0.977 | 1.000 | 1.000 | 0.980 |
| aluminium_can | 0.969 | 1.000 | 1.000 | 0.975 |
| glass_bottle | 1.000 | 0.852 | 1.000 | 0.925 |
| **All** | **0.982** | **0.951** | **1.000** | **0.960** |

At confidence threshold **0.4** (IoU ≥ 0.5): 40 actual objects, 38 correct, 1 missed, 0 false detections and 1 misclassification (a glass bottle detected as PET).

<p align="center">
  <img src="docs/docs/confusion_matrix_test.png" width="420" alt="Confusion matrix on the test split">
  <img src="docs/docs/training_curves_640.png" width="420" alt="Training curves">
</p>

> ⚠️ **About these numbers:** the test scores are very high (mAP50 = 1.0) because the test images come from the same Roboflow project as the training images and look similar. Real-world performance in new locations is lower, which is why the real-world tests below matter more.

### Real-world tests

| Test | Location | Actual | Detected | Missed | False | Misclassified | FPS |
|---|---|:--:|:--:|:--:|:--:|:--:|:--:|
| Indoor | University laboratory | 5 (1 can, 1 glass, 3 PET) | 5 | 0 | 0 | 0 | – |

All five objects were new bottles and cans that were **not part of the dataset**, and the model detected and classified every one of them correctly, which shows that it generalises beyond the training images.

### Test videos

Recordings of the app running in the university laboratory (indoor test). Click a link, then **View raw** (or the download button) to watch it:

- 🎬 [Lab test 1](videos/snimka1.mp4)
- 🎬 [Lab test 2](videos/snimka2.mp4)
- 🎬 [Lab test 3](videos/snimka3.mp4)
- 🎬 [Lab test 4](videos/snimka4.mp4)
- 🎬 [Lab test 5](videos/snimka5.mp4)

### Example detections

| Detections on validation images |
|:--:|
| <img src="docs/docs/example_detections.jpg" width="600"> |

---

## ⚠️ Limitations

No detector recognises every bottle perfectly. Accuracy depends mostly on the training data. The most common errors are:

- **PET vs glass confusion**, since both can be transparent and reflective
- **Crushed cans** and **bottles without labels**
- **Small or distant objects**, objects in **grass or leaves**, and **low light**
- **Look-alike objects** such as paper cups, plastic bags and food packaging, which cause false detections

The best ways to improve the model are more diverse images (locations, surfaces, lighting, distances, angles), **hard-negative** images without targets, balanced classes, consistent annotations, and training images taken with the same camera used in the demo.

---

## 👥 Team

| Name | Role |
|---|---|
| Sandra Karova | Data collection & annotation |
| Stefanija Fileva | Model training & evaluation |
| Krume Tasev | Real-time application |
| Mario Ivanov | Testing & documentation |

---

## 🙏 Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Roboflow](https://roboflow.com) for annotation and dataset management
- [OpenCV](https://opencv.org)

<div align="center">

*Made as a student project in computer vision and artificial intelligence.*

</div>
