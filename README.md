# CAD2Real Inspector — VizExperts AI Developer Intern Assignment

Production-grade **CAD-to-Real Assembly Verification Engine** for **Problem Statement 1** (part presence, absence, and displacement/small-change detection with visual highlighting) and **Problem Statement 2** (high-level metric 3D architecture for location & dimension conformance).

---

## Key Engineering Highlights

1. **Domain-Invariant CAD ↔ Real Alignment (`src/cad2real/aligner.py`):**
   - Synthetic CAD renders (`FG_00.png`) and physical photographs (`BG_00*.png`) differ sharply in color, lighting, and texture, causing naive SIFT/ORB matching to fail.
   - Aligns CAD to Real via **Sobel Gradient-Magnitude Enhanced Correlation Coefficient (ECC) Affine Registration** masked to the CAD foreground region, guarded by affine sanity checks and edge-recall validation.
2. **3D Stencil Channel Decoding & Z-Fighting Filtering (`src/cad2real/loader.py`):**
   - Extracts stencil IDs encoded in the Red channel of `Mask_00_00.bmp` (and supports standard grayscale masks).
   - Separates **contiguous visible CAD parts** from **1-pixel occluded/rear Z-fighting artifacts** (e.g., internal nuts behind metal plates in `0000.json`), auditing occluded parts separately rather than triggering false alarms.
3. **Multi-Signal Part Verification & Small-Change Detection (`src/cad2real/verifier.py`):**
   - **DINOv2 ViT-S/14 (`timm`)** cosine similarity on CLAHE luminance-normalized crops (removes synthetic CAD color bias).
   - **Gradient Magnitude Correlation** between aligned Real and CAD boundaries.
   - **Deeply Eroded Core Texture & Gradient Energy** (distinguishes real 3D metallic bolts from empty mounting holes like `TestCase2`).
   - **Quantization / Flat-Fill Gate** (catches painted-out regions like `BG_00_TestImage.png` and 2-color brush-masked defects like `BG_00_TestImage3.png`).
   - **Location-Shift / Small-Change Detector** (flags displaced, rotated, resized, or partially altered fasteners like `BG_00_TestImage2.png` in **amber** even when physically present).
4. **Interactive FastAPI Web Dashboard & Exportable Submission Composite (`src/cad2real/api.py`, `frontend/index.html`):**
   - Supports all 5 built-in benchmark cases plus live 4-file uploads (`Real`, `CAD`, `Mask`, `JSON`).
   - Renders **Green = Present (Nominal)**, **Amber = Shifted / Altered**, and **Red = Absent**, and exports a 3-panel composite (`submission_composite.png`) ready for submission.

---

## Validated Benchmark Results (All 5 Dataset Scenarios)

| Case ID | Scenario | Nominal | Shifted / Altered | Absent | Flagged Parts |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `case1_clean` | `BG_00.png` (Baseline) | **14 / 14** | 0 | 0 | None |
| `case1_test1` | `BG_00_TestImage.png` | **12 / 14** | 0 | **2** | `large_washer_1`, `hex nut ... 1.021` (Absent) |
| `case1_test2` | `BG_00_TestImage2.png` | **12 / 14** | **2** | 0 | `large_washer_1`, `hex nut ... 1.021` (Shifted/Altered) |
| `case1_test3` | `BG_00_TestImage3.png` | **13 / 14** | 0 | **1** | `hex nut ... 1.017` (Absent) |
| `case2_sidecover` | `TestCase2/BG_00.png` | **6 / 8** | 0 | **2** | `Bolts_M8_2`, `Bolts_M8_1` (Absent) |

---

## How to Clone & Run Locally

### Prerequisites
- **Python 3.12** (`>=3.12,<3.13`)
- **[`uv`](https://docs.astral.sh/uv/)** package manager (recommended), or standard `pip`
- *(Optional)* Docker if running containerized

### Option A: Quickstart with `uv` (Recommended)

1. **Clone the repository:**
   ```bash
   git clone <YOUR_REPO_URL>
   cd <REPO_DIR>
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```

3. **Start the interactive web dashboard:**
   ```bash
   HF_HUB_DISABLE_XET=1 uv run uvicorn cad2real.api:app --app-dir src --host 0.0.0.0 --port 8000
   ```
   > **First-run note:** On the very first run, `timm` downloads the pretrained `vit_small_patch14_dinov2.lvd142m` weights (~88 MB) once into your local HuggingFace cache (`HF_HUB_DISABLE_XET=1` ensures fast standard HTTPS download). On subsequent runs, you can use `HF_HUB_OFFLINE=1` for instant offline startup:
   > ```bash
   > HF_HUB_OFFLINE=1 .venv/bin/uvicorn cad2real.api:app --app-dir src --host 0.0.0.0 --port 8000
   > ```

4. **Open the app in your browser:**
   Visit **http://localhost:8000**
   - Click any case in **Benchmark Cases** on the left sidebar, or upload your own `Real`, `CAD`, `Mask`, and `JSON` files under **Custom Inspection Upload**.
   - Click **Download Output Screenshot** to save the submission composite PNG.
   - Open the **PS2: Location & Dimension Architecture** tab to inspect the metric 3D architecture.

---

### Option B: Standard `pip` Setup (Without `uv`)

```bash
git clone <YOUR_REPO_URL>
cd <REPO_DIR>
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install fastapi "uvicorn[standard]" python-multipart pydantic numpy opencv-python-headless pillow scipy scikit-image torch torchvision timm kornia pytest httpx
PYTHONPATH=src HF_HUB_DISABLE_XET=1 uvicorn cad2real.api:app --app-dir src --host 0.0.0.0 --port 8000
```

---

### Run Batch CLI & Automated Tests

- **Generate composites (`outputs/<case_id>/submission_composite.png`) and JSON reports (`report.json`) for all 5 cases:**
  ```bash
  PYTHONPATH=src uv run python -m cad2real.cli inspect --all
  ```

- **Inspect a single custom dataset from CLI:**
  ```bash
  PYTHONPATH=src uv run python -m cad2real.cli inspect \
    --real data/BG_00_TestImage.png \
    --cad data/FG_00.png \
    --mask data/Mask_00_00.bmp \
    --json data/0000.json
  ```

- **Run the `pytest` test suite (unit + accuracy + FastAPI endpoint tests):**
  ```bash
  uv run pytest -v
  ```

---

### Option C: Run with Docker

```bash
docker build -t cad2real-inspector .
docker run --rm -p 8000:8000 -v "$(pwd)/data:/app/data" cad2real-inspector
```
Then open **http://localhost:8000**.

---

## Project Structure

```text
├── data/                    # Benchmark CAD, Real, Mask (.bmp), and PartMap (.json) files
├── docs/
│   └── PS2_ARCHITECTURE.md  # Problem Statement 2 metric 3D architecture & GD&T spec
├── frontend/
│   └── index.html           # Interactive PS1 + PS2 web dashboard
├── src/cad2real/
│   ├── aligner.py           # Gradient-ECC affine CAD-to-Real registration
│   ├── api.py               # FastAPI server & multipart upload endpoints
│   ├── cli.py               # Batch & single-case CLI runner
│   ├── config.py            # Thresholds & device configuration
│   ├── loader.py            # Stencil channel decoder & Z-fighting visibility filter
│   ├── pipeline.py          # End-to-end inspection orchestrator
│   ├── schemas.py           # Typed Pydantic request/response models
│   ├── verifier.py          # DINOv2 + multi-signal presence & shift detector
│   └── visualizer.py        # Overlay renderer & 3-panel submission composite builder
├── tests/
│   └── test_pipeline.py     # Unit, accuracy, and API integration tests
├── Dockerfile
├── pyproject.toml
└── README.md
```

---

## Problem Statement 2 — Metric Location & Dimension Architecture
Full specification, Mermaid system diagrams, GD&T formulas, 2D-to-3D pose & ICP design, and production Triton/TensorRT deployment topology are documented in [`docs/PS2_ARCHITECTURE.md`](docs/PS2_ARCHITECTURE.md) and accessible interactively in the **PS2** tab of the web app.
