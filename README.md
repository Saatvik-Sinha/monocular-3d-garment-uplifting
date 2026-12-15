# Monocular 3D Human Uplifting — Track B (Garment Disentanglement)

**Authors:**
- **Saatvik Sinha** — `MT2025722`
- **Kanishk Shah** — `MT2025708`

Reconstructs a clothed 3D human with disentangled body and outer-garment layers from a single RGB image on a free **Google Colab NVIDIA T4 (16 GB VRAM)** GPU in under 20 minutes. The pipeline compares a feed-forward 3DGS baseline (**LHM-MINI**) against a garment-disentangled **Track B** pipeline (**TRELLIS + SMPLer-X + SAM 2 + non-destructive SDF penetration optimization**), achieving **< 1.0% cloth–body penetration** across all 11 benchmark subjects (`0.31% ± 0.06%` mean, `14.16 GB` peak VRAM, `5.57 min/subject`).

![Hero Ablation Grid](report/hero_ablation_grid.png)

---

## Key Highlights

- **4-Environment Multi-Conda Architecture:** Resolves conflicting PyTorch, CUDA, `mmcv-full`, `xformers`, and GCC requirements on Colab T4 by running each foundation model in its own isolated Conda environment via subprocess and exchanging standard artifacts (`.obj`, `.glb`, `.ply`, `.png`, `.json`) on disk.
- **Turing (T4) Hardware Adaptations:** Enforces `<= 15.0 GB` VRAM cap, `fp16`-only execution (no `bfloat16`), `ATTN_BACKEND=xformers` and `SPCONV_ALGO=native` for TRELLIS (no `--flash-attn`), and pinned GCC 11.4 inside Conda environments for CUDA 11.8/12.1 extension builds.
- **Canonical Front-Locked Alignment (Stage 2B):** Breaks 180° front/back ambiguity using SMPL-X nose-to-head-center vs. TRELLIS silhouette/foot orientation, locks rotations to the front hemisphere, centers torso Z-bounds, and canonicalizes both `inner_body.obj` and textured `trellis_aligned.glb` into a unified `+Y up, +Z front, +X right` frame.
- **SMPL-X-Guided Garment Disentanglement & Non-Destructive SDF Solver (Stage 2C):** Derives structured 2D SAM 2 prompts from projected SMPL-X anatomy, projects non-dilated garment masks onto TRELLIS with `< 2%` island removal and UV-preserving midpoint subdivision, freezes uncovered anatomy (head/neck, hands, feet at `0.0 cm`), inflates the garment shell smoothly, and tucks only hidden garment-covered inner-body vertices until penetration drops below `1.0%`.
- **Headless Pure-NumPy UV Rasterizer & Fair Evaluation (Stage 3):** Renders 6-panel ablation showcases (`Input RGB | SAM 2 Mask | Posed+RGB LHM Baseline | Before SDF Fix | Disentangled Layers (Body / Cloth 0° / Cloth 180°) | Full Track B`) with zero EGL/OpenGL dependencies, alongside Silhouette IoU, 2D Landmark Reprojection Error, Multi-View Identity Similarity (±15°, ±30°), and Penetration Rate.
- **Robust Input Sanitization:** Automatically decodes AVIF/WebP-in-`.jpg` images (`PIL` + `ffmpeg` fallback + EXIF transpose + `<= 1280px` cap) across all stages.

---

## Quantitative Benchmark Summary (N = 11 Subjects on T4)

Full per-subject metrics and analysis are available in [report/batch_results_summary.md](report/batch_results_summary.md), [report/final_report.md](report/final_report.md), and [final_report.pdf](final_report.pdf).

| Method Variant | Silhouette IoU ↑ | 2D Landmark Err ↓ | Identity Sim ↑ | Penetration Rate ↓ | Peak VRAM (GB) | Runtime (min/subj) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | 0.5999 ± 0.0617 | 0.0828 ± 0.0393 | 0.5818 ± 0.1145 | N/A (single mesh) | 14.16 | 2.05 ± 0.02 |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | 0.7197 ± 0.1352 | 0.0482 ± 0.0361 | 0.6374 ± 0.1188 | 16.03 ± 7.43% | 12.10 | 3.10 ± 0.07 |
| **3. Full Track B (Disentangled + SDF Fix)** | 0.6605 ± 0.1252 | 0.0672 ± 0.0444 | 0.6047 ± 0.1075 | **0.31 ± 0.06%** | 12.10 | 3.51 ± 0.10 |

- **Subjects Passed:** `11 / 11`
- **Overall Peak VRAM:** `14.16 GB` (`<= 15.0 GB` T4 cap)
- **Mean Total Runtime (Baseline + Track B + Eval):** `5.57 min / subject` (`< 20.0 min` budget)
- **Max Penetration After Fix:** `0.39%` (strictly `< 1.0%` across all 11 subjects)

---

## Repository Structure

```text
monocular-3d-garment-uplifting/
├── README.md                          # Project overview, benchmark summary, and Colab reproduction guide
├── CONTEXT.md                         # Living engineering state, stage log, and function index
├── final_report.pdf                   # Compiled 5-page technical report
├── requirements.txt                   # Lightweight orchestrator/mesh/eval dependencies
├── run_pipeline.ipynb                 # End-to-end Google Colab notebook (Cells 0.1–4.1)
├── configs/
│   └── default.yaml                   # Central paths, T4 guardrails, env names, checkpoints, and solver weights
├── data/
│   └── input/
│       ├── subject1.jpg               # Default benchmark input image
│       └── subject2.jpg .. subject11.jpg  # Full 11-subject benchmark set
├── src/
│   ├── __init__.py
│   ├── utils_io.py                    # StageProfiler, run_with_diagnostics, run_streamed, AVIF/WebP sanitizer, MD updater
│   ├── stage1_baseline_lhm.py         # Stage 1: LHM-MINI 3DGS inference, SH RGB extraction & marching-cubes mesh export
│   ├── stage2a_trellis.py             # Stage 2A: TRELLIS-image-large (xformers/native) -> sample.ply, .glb, .obj
│   ├── stage2b_smplerx.py             # Stage 2B: SMPLer-X (smpler_x_s32) + front-locked SO(3)/ICP canonical alignment
│   ├── stage2c_disentangle.py         # Stage 2C: SMPL-X-prompted SAM 2 (fp16), UV garment extraction & 3-phase SDF solver
│   ├── evaluate.py                    # Stage 3: Pure-NumPy UV rasterizer, metrics, 3-row ablation & 6-panel figure
│   └── batch_evaluate.py              # Resume-safe 11-subject batch runner, log archival & gallery builder
├── outputs/                           # Disk-based stage handoff artifacts (gitignored meshes/logs)
│   ├── stage1_lhm/                    # baseline_mesh.{obj,glb}, baseline_gaussians.ply, stage1_metadata.json
│   ├── stage2a_trellis/               # sample.ply, trellis_full.{glb,obj}, stage2a_metadata.json
│   ├── stage2b_smplerx/               # raw_smplx.obj, inner_body.obj, trellis_aligned.{obj,glb}, alignment_transform.json
│   └── stage2c_disentangle/           # garment_mask.png, garment_layer.{obj,glb}, inner_body_opt.obj, stage2c_metadata.json
└── report/
    ├── final_report.md                # Markdown source of the 5-page technical report
    ├── results_summary.md             # Single-subject stage execution log & 3-row ablation table
    ├── batch_results_summary.md       # Aggregate N=11 ablation table & per-subject breakdown
    ├── eval_metrics.json              # Single-subject JSON metrics
    ├── batch_summary.json             # Full N=11 JSON benchmark summary
    ├── ablation_renders.png           # Latest single-subject 6-panel visual comparison
    ├── hero_ablation_grid.png         # Cropped 5-subject hero visual grid (subjects 1, 5, 8, 9, 11)
    ├── failure_cases_grid.png         # Failure case diagnosis grid (subjects 3, 4)
    └── batch_ablation_grid.png        # Full 11-subject stacked ablation gallery
```

---

## Isolated Model Environments

Upstream dependencies conflict across the four models, so `run_pipeline.ipynb` executes each model in its own isolated Conda environment via subprocess and exchanges `.obj`, `.glb`, `.ply`, `.png`, `.npy`, and `.json` files through `outputs/`:

| Stage | Model | Environment | Key T4 (16 GB) Setting |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `3DAIGC/LHM-MINI` | `env_lhm` (Python 3.10, CUDA 12.1.1, GCC 11.4) | Low-VRAM `LHM-MINI` via `inference_mesh.sh`, `TORCH_CUDA_ARCH_LIST=7.5` |
| **Stage 2A** | `microsoft/TRELLIS-image-large` | `trellis` (Python 3.10, PyTorch 2.4.0+cu118, GCC 11.4) | `ATTN_BACKEND=xformers`, `SPCONV_ALGO=native` (no `--flash-attn`), frees pipeline before `to_glb` |
| **Stage 2B** | `SMPLer-X` (`smpler_x_s32`) | `smplerx` (Python 3.8, PyTorch 1.12.0+cu113, `mmcv-full==1.7.1`) | Small checkpoint variant (`smpler_x_s32.pth.tar`), `numpy<1.24` |
| **Stage 2C** | `SAM 2` (`sam2.1_hiera_tiny`) | `env_sam2` (Python 3.10, PyTorch 2.5.1+cu121) | `torch.float16` autocast (no `bfloat16` on Turing), `SAM2_BUILD_CUDA=0` |

---

## How to Reproduce in Google Colab

### 1. Open the Notebook from GitHub

1. Open Google Colab (`colab.research.google.com`).
2. Select **File -> Open notebook -> GitHub**.
3. Enter `Saatvik-Sinha/monocular-3d-garment-uplifting` and open `run_pipeline.ipynb`.

### 2. Select a T4 GPU Runtime

1. Click **Runtime -> Change runtime type**.
2. Set **Hardware accelerator** to **T4 GPU (16 GB VRAM)** and click **Save**.

### 3. Configure the `GH_TOKEN` Colab Secret

Cell 0.1 clones `https://github.com/Saatvik-Sinha/monocular-3d-garment-uplifting.git` using `google.colab.userdata.get("GH_TOKEN")` so the notebook runs without interactive prompts:

1. On GitHub, go to **Settings -> Developer settings -> Personal access tokens -> Tokens (classic)** and click **Generate new token (classic)**.
2. Set a short expiration (for example, 7 days), leave scopes unchecked (read-only access is sufficient once the repository is public), and copy the generated token.
3. In Colab, click the **Key (Secrets)** icon in the left sidebar.
4. Add a secret named `GH_TOKEN`, paste the token as its value, and toggle **Notebook access** ON.

### 4. Prepare Input Images and Upstream Checkpoints

- Default input RGB image(s) are read from `data/input/` (`subject1.jpg` .. `subject11.jpg`). To test a custom image, upload an RGB `.png` or `.jpg` into `data/input/` after Cell 0.1 clones the repository.
- Upstream checkpoints and body models are configured in `configs/default.yaml` and automatically downloaded/linked by the notebook setup cells:
  - **Stage 1 (LHM — Cell 1.3):** Downloads and extracts `LHM_prior_model.tar` and `arcface_resnet18.pth` alongside the Hugging Face `3DAIGC/LHM-MINI` weights.
  - **Stage 2B (SMPLer-X — Cell 2B.3):** Downloads `smpler_x_s32.pth.tar` (from `caizhongang/SMPLer-X`) and the Faster R-CNN COCO detector, and symlinks the SMPL-X body model files (`SMPLX_NEUTRAL.npz`, `SMPLX_MALE.npz`, `SMPLX_FEMALE.npz`, etc.) from Stage 1's `LHM/pretrained_models/human_model_files/`.
  - **Stage 2C (SAM 2 — Cell 2C.2):** Downloads `sam2.1_hiera_tiny.pt` automatically.

### 5. Run Stages Sequentially

Run the cells in order without restarting or reloading the browser tab between stages (each environment install cell is idempotent and only needs to run once per active Colab session):

1. **Stage 0 (Cells 0.1–0.3 — Setup & Smoke Test):** Clones/pulls the repository, verifies the T4 GPU with `nvidia-smi`, installs `requirements.txt`, and tests `StageProfiler` and `run_with_diagnostics()`.
2. **Stage 1 (Cells 1.1–1.4 — `src/stage1_baseline_lhm.py`):** Installs Miniforge3 + `env_lhm`, downloads weights, reconstructs the clothed baseline mesh + SH RGB colors, and writes `outputs/stage1_lhm/baseline_mesh.{obj,glb}`.
3. **Stage 2A (Cells 2A.1–2A.3 — `src/stage2a_trellis.py`):** Installs `trellis`, runs `microsoft/TRELLIS-image-large`, and exports `outputs/stage2a_trellis/trellis_full.glb` and `outputs/stage2a_trellis/trellis_full.obj`.
4. **Stage 2B (Cells 2B.1–2B.4 — `src/stage2b_smplerx.py`):** Installs `smplerx`, estimates SMPL-X parameters, aligns the body to `trellis_full.obj` in a canonical front-locked frame, and writes `outputs/stage2b_smplerx/inner_body.obj`, `trellis_aligned.{obj,glb}`, and `alignment_transform.json`.
5. **Stage 2C (Cells 2C.1–2C.3 — `src/stage2c_disentangle.py`):** Installs `env_sam2`, segments the outer garment into `outputs/stage2c_disentangle/garment_mask.png`, separates UV-textured `garment_layer.{obj,glb}`, and runs the non-destructive 3-phase SDF solver into `inner_body_opt.obj` targeting `< 1.0%` cloth–body penetration.
6. **Stage 3 (Cell 3.1 — `src/evaluate.py`):** Computes Silhouette IoU, 2D landmark reprojection error, multi-view identity similarity (yaw angles `±15°` and `±30°`), cloth penetration rate, peak VRAM, and runtime, updating `report/results_summary.md` and `report/ablation_renders.png`.
7. **Batch Cell (Cell 4.1 — `src/batch_evaluate.py`, Optional):** Runs the full resume-safe pipeline across all 11 images in `data/input/` once single-image verification passes, writing `report/batch_results_summary.md` and `report/batch_ablation_grid.png`.

---

## Inspecting Outputs and Troubleshooting

- **Metrics and Ablation Tables:** Open [report/results_summary.md](report/results_summary.md) (single subject) or [report/batch_results_summary.md](report/batch_results_summary.md) (all 11 subjects) to compare (1) Baseline (`LHM-MINI`), (2) `TRELLIS + SMPLer-X` before penetration optimization, and (3) Full Track B after signed-distance penetration optimization.
- **Technical Report & Visual Grids:** See [final_report.pdf](final_report.pdf) / [report/final_report.md](report/final_report.md), along with [report/hero_ablation_grid.png](report/hero_ablation_grid.png), [report/failure_cases_grid.png](report/failure_cases_grid.png), and [report/batch_ablation_grid.png](report/batch_ablation_grid.png).
- **3D Meshes:** Download `.obj` and UV-textured `.glb` files from `outputs/` and inspect them in Blender or MeshLab.
- **Diagnostics:** Every stage cell runs inside `run_with_diagnostics()`, which prints a `=== DIAGNOSTIC BLOCK ===` containing the stage name, file path, function name, line number, peak VRAM, and traceback if an error occurs.
