# Monocular 3D Human Uplifting — Track B (Garment Disentanglement)

**Authors:**
- **Saatvik Sinha** — `MT2025722`
- **Kanishk Shah** — `MT2025708`

Reconstructs a clothed 3D human with disentangled body and outer-garment layers from a single RGB image on a free **Google Colab NVIDIA T4 (16 GB VRAM)** GPU in under 20 minutes. The **V2** pipeline compares a feed-forward 3DGS baseline (**LHM-MINI**) against a garment-disentangled **Track B** pipeline (**TRELLIS `simplify=0.70` / 2048px UV + SMPLer-X `b32` + 6-View White-Bg SAM 2 `B+` MRF Partitioning + Exact Watertight SMPL-X Body-SDF Cloth Draping**), achieving **0.01% ± 0.02% cloth–body penetration** (**9/11 subjects at `0.00%`**, max `0.08%`, `0.00 cm` body denting) across all 11 benchmark subjects within **`14.16 GB` peak VRAM** and **`7.34 min/subject`**.

![Hero Ablation Grid](report/hero_ablation_grid.png)

---

## Key Highlights

- **4-Environment Multi-Conda Architecture:** Resolves conflicting PyTorch, CUDA, `mmcv-full`, `xformers`, and GCC requirements on Colab T4 by running each foundation model in its own isolated Conda environment via subprocess and exchanging standard artifacts (`.obj`, `.glb`, `.ply`, `.png`, `.json`) on disk, with automatic `PIP_NO_CACHE_DIR=1` and `free_colab_disk_cache()` to prevent Colab overlayfs disk-full errors.
- **Turing (T4) Hardware Adaptations:** Enforces `<= 15.0 GB` VRAM cap, `fp16`-only execution (no `bfloat16`), `ATTN_BACKEND=xformers` and `SPCONV_ALGO=native` for TRELLIS (no `--flash-attn`, with `texture_size=2048 -> 1024` OOM fallback), and pinned GCC 11.4 inside Conda environments for CUDA 11.8/12.1 extension builds.
- **Canonical Front-Locked Alignment (Stage 2B):** Upgrades to **`smpler_x_b32`** (103M params), breaks 180° front/back ambiguity using SMPL-X nose-to-head-center vs. TRELLIS silhouette/foot orientation, locks rotations to the front hemisphere, centers torso Z-bounds, and canonicalizes both `inner_body.obj` and textured `trellis_aligned.glb` into a unified `+Y up, +Z front, +X right` frame.
- **Multi-View 3D SAM 2 + MRF Partitioning & Watertight Body-SDF Draping (Stage 2C):** Renders `trellis_aligned.glb` on a clean pure-white background from 6 azimuths (`0°..300°`), prompts **`sam2.1_hiera_base_plus.pt`** (`fp16`) with projected SMPL-X anatomy, back-projects visibility-weighted masks with 8-iter sparse face-adjacency MRF smoothing into disjoint UV-textured `garment_layer.glb` + `non_garment_layer.glb`, and drapes penetrating cloth outward against the exact Baerentzen–Aanaes watertight SMPL-X Body-SDF while keeping `inner_body_opt.obj` **100% un-dented (`0.00 cm`)**.
- **2x SSAA Studio-Shaded Pure-NumPy UV Rasterizer & Fair Evaluation (Stage 3):** Renders 6-panel ablation showcases (`Input RGB | SAM 2 Mask | Posed+RGB LHM Baseline | Before SDF Fix | Disentangled Layers (Body / Cloth 0° / Cloth 180°) | Full Textured Track B`) with 2x SSAA (`LANCZOS`), soft directional studio lighting, and zero EGL/OpenGL dependencies, alongside Silhouette IoU, 2D Landmark Reprojection Error, Multi-View Identity Similarity (±15°, ±30°), and exact watertight Penetration Rate.
- **Robust Input Sanitization:** Automatically decodes AVIF/WebP-in-`.jpg` images (`PIL` + `ffmpeg` fallback + EXIF transpose + `<= 1280px` cap) across all stages (`11/11` batch reliability).

---

## Quantitative Benchmark Summary (N = 11 Subjects on T4, V2)

Full per-subject metrics and V1-vs-V2 ablations are available in [report/batch_results_summary.md](report/batch_results_summary.md), [report/final_report.md](report/final_report.md), and [final_report.pdf](final_report.pdf).

| Method Variant | Silhouette IoU ↑ | 2D Landmark Err ↓ | Identity Sim ↑ | Penetration Rate ↓ | Peak VRAM (GB) | Runtime (min/subj) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | 0.5569 ± 0.0771 | 0.1166 ± 0.0607 | 0.5729 ± 0.1259 | N/A (single mesh) | 14.16 | 1.99 ± 0.02 |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | 0.7033 ± 0.1663 | 0.0798 ± 0.0707 | 0.6415 ± 0.1473 | 22.15 ± 10.59% | 12.45 | 4.23 ± 0.41 |
| **3. Full Track B (Disentangled + SDF Fix)** | **0.6989 ± 0.1622** | **0.0813 ± 0.0720** | **0.6377 ± 0.1534** | **0.01 ± 0.02%** | **12.45** | **5.36 ± 0.66** |

- **Subjects Passed:** `11 / 11` (Track B beats LHM-MINI Silhouette IoU on **10 / 11** subjects)
- **Overall Peak VRAM:** `14.16 GB` (`<= 15.0 GB` T4 cap)
- **Mean Total Runtime (Baseline + Track B + Eval):** `7.34 min / subject` (`< 20.0 min` budget)
- **Cloth–Body Penetration After Fix:** `0.01% ± 0.02%` (**9 / 11 subjects at `0.00%`**, max `0.08%`, `0.00 cm` body gouging)

---

## Repository Structure

```text
monocular-3d-garment-uplifting/
├── README.md                          # Project overview, V2 benchmark summary, and Colab reproduction guide
├── CONTEXT.md                         # Living engineering state, stage log, and function index
├── final_report.pdf                   # Compiled 5-page technical report
├── requirements.txt                   # Lightweight orchestrator/mesh/eval dependencies
├── run_pipeline.ipynb                 # End-to-end Google Colab notebook (Cells 0.1–4.2, main branch)
├── configs/
│   └── default.yaml                   # Central paths, T4 guardrails, env names, V2 checkpoints, and solver weights
├── data/
│   └── input/
│       ├── subject1.jpg               # Default benchmark input image
│       └── subject2.jpg .. subject11.jpg  # Full 11-subject benchmark set
├── src/
│   ├── __init__.py
│   ├── utils_io.py                    # StageProfiler, run_with_diagnostics, run_streamed, AVIF/WebP sanitizer, disk cache cleaner
│   ├── stage1_baseline_lhm.py         # Stage 1: LHM-MINI 3DGS inference, SH RGB extraction & marching-cubes mesh export
│   ├── stage2a_trellis.py             # Stage 2A: TRELLIS-image-large (simplify=0.70, tex=2048 w/ OOM->1024 fallback)
│   ├── stage2b_smplerx.py             # Stage 2B: SMPLer-X (smpler_x_b32) + front-locked SO(3)/ICP canonical alignment
│   ├── stage2c_disentangle.py         # Stage 2C: 6-view white-bg SAM 2 B+ (fp16), MRF partition & watertight Body-SDF draping
│   ├── evaluate.py                    # Stage 3: 2x SSAA studio-lit pure-NumPy UV rasterizer, full textured composition & metrics
│   ├── batch_evaluate.py              # Resume-safe 11-subject batch runner, log archival & gallery builder
│   ├── build_report_figures.py        # Pure-PIL CPU slicer for hero_ablation_grid.png & failure_cases_grid.png
│   └── demo_garment_swap.py           # Standalone post-processing virtual try-on / 3D garment swap module (Cell 4.2)
├── outputs/                           # Disk-based stage handoff artifacts (gitignored meshes/logs)
│   ├── stage1_lhm/                    # baseline_mesh.{obj,glb}, baseline_gaussians.ply, stage1_metadata.json
│   ├── stage2a_trellis/               # sample.ply, trellis_full.{glb,obj}, stage2a_metadata.json
│   ├── stage2b_smplerx/               # raw_smplx.obj, inner_body.obj, trellis_aligned.{obj,glb}, alignment_transform.json
│   └── stage2c_disentangle/           # garment_mask.png, garment_layer.{obj,glb}, non_garment_layer.{obj,glb}, inner_body_opt.obj
└── report/
    ├── final_report.md                # Markdown source of the V2 5-page technical report + Appendix A
    ├── results_summary.md             # Single-subject V2 stage execution log & 3-row ablation table
    ├── batch_results_summary.md       # Aggregate V2 N=11 ablation table & per-subject breakdown
    ├── eval_metrics.json              # Single-subject V2 JSON metrics
    ├── batch_summary.json             # Full V2 N=11 JSON benchmark summary
    ├── ablation_renders.png           # Latest single-subject V2 6-panel visual comparison
    ├── hero_ablation_grid.png         # Cropped V2 5-subject hero visual grid (subjects 1, 7, 9, 10, 11)
    ├── failure_cases_grid.png         # V2 challenging/failure diagnosis grid (subjects 3, 4, 6)
    └── batch_ablation_grid.png        # Full V2 11-subject stacked ablation gallery
```

---

## Isolated Model Environments

Upstream dependencies conflict across the four models, so `run_pipeline.ipynb` executes each model in its own isolated Conda environment via subprocess and exchanges `.obj`, `.glb`, `.ply`, `.png`, `.npy`, and `.json` files through `outputs/`:

| Stage | Model | Environment | Key T4 (16 GB) Setting |
| :--- | :--- | :--- | :--- |
| **Stage 1** | `3DAIGC/LHM-MINI` | `env_lhm` (Python 3.10, CUDA 12.1.1, GCC 11.4) | Low-VRAM `LHM-MINI` via `inference_mesh.sh`, `TORCH_CUDA_ARCH_LIST=7.5` |
| **Stage 2A** | `microsoft/TRELLIS-image-large` | `trellis` (Python 3.10, PyTorch 2.4.0+cu118, GCC 11.4) | `ATTN_BACKEND=xformers`, `SPCONV_ALGO=native`, `simplify=0.70`, `tex=2048` (OOM$\to$1024 fallback) |
| **Stage 2B** | `SMPLer-X` (`smpler_x_b32`) | `smplerx` (Python 3.8, PyTorch 1.12.0+cu113, `mmcv-full==1.7.1`) | Base 103M checkpoint (`smpler_x_b32.pth.tar`, auto-downloaded), `numpy<1.24` |
| **Stage 2C** | `SAM 2` (`sam2.1_hiera_base_plus`) | `env_sam2` (Python 3.10, PyTorch 2.5.1+cu121) | 6-view white-bg `torch.float16` autocast (no `bfloat16`), `SAM2_BUILD_CUDA=0` |

---

## How to Reproduce in Google Colab

### 1. Open the Notebook from GitHub

1. Open Google Colab (`colab.research.google.com`).
2. Select **File -> Open notebook -> GitHub**.
3. Enter `Saatvik-Sinha/monocular-3d-garment-uplifting` (`main` branch) and open `run_pipeline.ipynb`.

### 2. Select a T4 GPU Runtime

1. Click **Runtime -> Change runtime type**.
2. Set **Hardware accelerator** to **T4 GPU (16 GB VRAM)** and click **Save**.

### 3. Configure the `GH_TOKEN` Colab Secret

Cell 0.1 clones/pulls `main` from `https://github.com/Saatvik-Sinha/monocular-3d-garment-uplifting.git` using `google.colab.userdata.get("GH_TOKEN")` so the notebook runs without interactive prompts:

1. On GitHub, go to **Settings -> Developer settings -> Personal access tokens -> Tokens (classic)** and click **Generate new token (classic)**.
2. Set a short expiration (for example, 7 days), leave scopes unchecked (read-only access is sufficient once the repository is public), and copy the generated token.
3. In Colab, click the **Key (Secrets)** icon in the left sidebar.
4. Add a secret named `GH_TOKEN`, paste the token as its value, and toggle **Notebook access** ON.

### 4. Prepare Input Images and Upstream Checkpoints

- Default input RGB image(s) are read from `data/input/` (`subject1.jpg` .. `subject11.jpg`). To test a custom image, upload an RGB `.png` or `.jpg` into `data/input/` after Cell 0.1 clones the repository.
- Upstream checkpoints and body models are configured in `configs/default.yaml` and automatically downloaded/linked:
  - **Stage 1 (LHM — Cell 1.3):** Downloads and extracts `LHM_prior_model.tar` and `arcface_resnet18.pth` alongside Hugging Face `3DAIGC/LHM-MINI` weights.
  - **Stage 2B (SMPLer-X — Cell 2B.3 & Stage 2B runner):** Auto-downloads `smpler_x_b32.pth.tar` (from `caizhongang/SMPLer-X`) and the Faster R-CNN COCO detector, and symlinks SMPL-X body models from Stage 1's `LHM/pretrained_models/human_model_files/`.
  - **Stage 2C (SAM 2 — Cell 2C.2 & Stage 2C runner):** Auto-downloads `sam2.1_hiera_base_plus.pt` (with fallback to `sam2.1_hiera_tiny.pt`).

### 5. Run Stages Sequentially

Run the cells in order without restarting or reloading the browser tab between stages (each environment install cell is idempotent and automatically purges pip/conda caches to stay within Colab disk limits):

1. **Stage 0 (Cells 0.1–0.3 — Setup & Smoke Test):** Clones/pulls `main`, sets `PIP_NO_CACHE_DIR=1`, verifies the T4 GPU with `nvidia-smi`, installs `requirements.txt`, and tests `StageProfiler` and `run_with_diagnostics()`.
2. **Stage 1 (Cells 1.1–1.4 — `src/stage1_baseline_lhm.py`):** Installs Miniforge3 + `env_lhm`, downloads weights, reconstructs the clothed baseline mesh + SH RGB colors, and writes `outputs/stage1_lhm/baseline_mesh.{obj,glb}`.
3. **Stage 2A (Cells 2A.1–2A.3 — `src/stage2a_trellis.py`):** Installs `trellis`, runs `microsoft/TRELLIS-image-large` (`simplify=0.70`, `texture_size=2048`), and exports `outputs/stage2a_trellis/trellis_full.glb` and `trellis_full.obj`.
4. **Stage 2B (Cells 2B.1–2B.4 — `src/stage2b_smplerx.py`):** Installs `smplerx`, runs `smpler_x_b32`, aligns the body to `trellis_full.obj` in a canonical front-locked frame, and writes `outputs/stage2b_smplerx/inner_body.obj`, `trellis_aligned.{obj,glb}`, and `alignment_transform.json`.
5. **Stage 2C (Cells 2C.1–2C.3 — `src/stage2c_disentangle.py`):** Installs `env_sam2`, renders 6 clean white-bg views of `trellis_aligned.glb`, runs `sam2.1_hiera_base_plus.pt` (`fp16`), partitions UV-textured `garment_layer.{obj,glb}` + `non_garment_layer.{obj,glb}` via 3D MRF smoothing, and runs exact watertight SMPL-X Body-SDF cloth draping (`Pen < 0.5%`, `0.00 cm` body denting).
6. **Stage 3 (Cell 3.1 — `src/evaluate.py`):** Renders 2x SSAA studio-lit composed Track B outputs, computes Silhouette IoU, 2D landmark reprojection error, multi-view identity similarity (`±15°`, `±30°`), exact watertight penetration rate, peak VRAM, and runtime, updating `report/results_summary.md` and `report/ablation_renders.png`.
7. **Batch Cell (Cell 4.1 — `src/batch_evaluate.py`, Optional):** Runs the full resume-safe V2 pipeline across all 11 images in `data/input/`, writing `report/batch_results_summary.md`, `report/batch_summary.json`, and `report/batch_ablation_grid.png`.

---

## Inspecting Outputs and Troubleshooting

- **Metrics and Ablation Tables:** Open [report/results_summary.md](report/results_summary.md) (single subject) or [report/batch_results_summary.md](report/batch_results_summary.md) (all 11 subjects) to compare (1) Baseline (`LHM-MINI`), (2) `TRELLIS + SMPLer-X` before draping, and (3) Full Track B after watertight Body-SDF cloth draping.
- **Technical Report & Visual Grids:** See [final_report.pdf](final_report.pdf) / [report/final_report.md](report/final_report.md), along with [report/hero_ablation_grid.png](report/hero_ablation_grid.png), [report/failure_cases_grid.png](report/failure_cases_grid.png), and [report/batch_ablation_grid.png](report/batch_ablation_grid.png).
- **3D Meshes:** Download `.obj` and UV-textured `.glb` files from `outputs/` and inspect them in Blender or MeshLab.
- **Diagnostics:** Every stage cell runs inside `run_with_diagnostics()`, which prints a `=== DIAGNOSTIC BLOCK ===` containing the stage name, file path, function name, line number, peak VRAM, and traceback if an error occurs.
