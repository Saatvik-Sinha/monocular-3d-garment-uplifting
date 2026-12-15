# CONTEXT.md — Living Project State

> **Project:** Monocular 3D Human Uplifting — Track B (Garment Disentanglement)  
> **Target GPU:** Google Colab Free Tier NVIDIA T4 (16 GB VRAM, Turing; peak cap `<= 15.0 GB`, `fp16` only, no `bfloat16`, total runtime `< 20 min`).  
> **Local Machine Rule:** CPU-only; only `py_compile`, YAML/JSON parsing, and static checks are permitted locally.

---

## 1. Stage Status Dashboard

| Stage | Scope | Status |
| :--- | :--- | :--- |
| **Stage 0** | Scaffold, `requirements.txt`, `configs/default.yaml`, `src/utils_io.py`, `run_pipeline.ipynb` (Cells 0.1–0.3), `CONTEXT.md` | **COMPLETED** |
| **Stage 1** | Baseline — LHM (`3DAIGC/LHM-MINI`) -> `outputs/stage1_lhm/baseline_mesh.obj` (14.15 GB VRAM, 113.4s, V=11,076, F=22,068) | **COMPLETED** |
| **Stage 2A** | Diffusion 3D Prior — TRELLIS (`microsoft/TRELLIS-image-large`) -> `outputs/stage2a_trellis/trellis_full.obj` (10.01 GB VRAM, 133.4s, V=3,931, F=5,480) | **COMPLETED** |
| **Stage 2B** | Inner Body Prior — SMPLer-X (`smpler_x_s32`) + alignment -> `outputs/stage2b_smplerx/inner_body.obj` (10.74 GB VRAM, 19.5s, V=10,475, F=20,908, IoU=0.560) | **COMPLETED** |
| **Stage 2C** | Garment Disentanglement — SAM 2 (`sam2.1_hiera_tiny.pt`, `fp16`) + 2D->3D projection + SDF solver (`52.63% -> 0.47% < 1.0%`, 0.88 GB VRAM, 12.3s) | **COMPLETED** |
| **Stage 3** | Evaluation (`src/evaluate.py`) & 3-row Ablation Table in `report/results_summary.md` + `report/ablation_renders.png` (Pen: 59.55% -> 0.21%, Peak VRAM: 14.15 GB, Total: 4.64 min) | **COMPLETED** |
| **Batch** | Multi-Subject Benchmark (`src/batch_evaluate.py`, Cell 4.1): **11/11 passed** on T4 (`14.16 GB` peak VRAM, `5.57 min/subj`, Pen `16.03% -> 0.31%`, Track B IoU `0.6605` vs LHM `0.5999`) | **COMPLETED** |
| **Checkpoint A** | Fixes 1–4: AVIF/WebP sanitizer + log archival, Stage 2B front-lock/centering, Stage 2C SMPL-X SAM 2 prompts + non-destructive SDF solver (`subject1`: Pen 27.80% -> 0.33%, IoU 0.7534, LM Err 0.0374) | **COMPLETED** |
| **Checkpoint B** | Fixes 5–7 + Polish: UV texture preservation (`trellis_aligned.glb`, `garment_layer.glb`), pure-NumPy Z-buffered UV rasterizer, posed+RGB LHM baseline, stray-island removal, 6-panel showcase (`Body | Cloth 0° & 180°`) | **COMPLETED** |
| **Final Report** | 5-page rubric-aligned technical report (`report/final_report.md`) + Appendix A + cropped hero & failure visual grids | **COMPLETED** |
| **V2-Checkpoint 1** | Upgrades 1–4: TRELLIS `simplify=0.70`/`tex=2048` (OOM->1024 fallback), `smpler_x_b32` auto-dl, 6-view white-bg `sam2.1_hiera_base_plus` + MRF graph-cut (`garment` + `non_garment`), exact watertight SMPL-X Body-SDF draping (`0.0 cm` body gouging, `<0.5%` pen) | **READY FOR COLAB TEST** |
| **V2-Checkpoint 2** | Upgrades 5–7: Full textured composition in Panel 6 (`non_garment` + draped `garment`), 2x SSAA + studio lighting in `evaluate.py`, standalone virtual try-on demo (`src/demo_garment_swap.py` + Cell 4.2) | **NEXT** |

---

## 2. What Was Built & Why

### Stage 0
* **Directory Scaffold** (`configs/`, `data/input/`, `outputs/{stage1_lhm,stage2a_trellis,stage2b_smplerx,stage2c_disentangle}/`, `report/`, `src/`): Empty folders tracked with `.gitkeep` for disk-based handoff across isolated Conda environments.
* **`requirements.txt`**: Lightweight orchestrator/mesh/eval packages (`trimesh`, `pyyaml`, `numpy`, `scipy`, `pillow`, `imageio`, `matplotlib`).
* **`configs/default.yaml`**: Central config for paths, T4 guardrails (`max_vram_gb: 15.0`, `use_fp16: true`, `allow_bf16: false`), isolated env names (`env_lhm`, `trellis`, `smplerx`, `env_sam2`), checkpoints, and `< 1.0%` penetration target. Flags Verification Checkpoints (`stage1_lhm.prior_model_archive_url`, `stage2b_smplerx.repo_url`).
* **`src/__init__.py`** & **`src/utils_io.py`**: CPU-safe lazy `torch` utilities (`StageProfiler`, `update_results_markdown`, `run_with_diagnostics` printing `=== DIAGNOSTIC BLOCK ===`, and `run_streamed` for live subprocess output).
* **`run_pipeline.ipynb` (Cells 0.1–0.3)**: Split into 3 focused cells: Cell 0.1 (private GitHub sync via `GH_TOKEN` + `sys.modules` `src.*` cache flush so `git pull` reloads modules without kernel restart), Cell 0.2 (`nvidia-smi` T4 check & `requirements.txt` install), Cell 0.3 (Stage 0 smoke test).

### Stage 1
* **`configs/default.yaml` (updated)**: Added `stage1_lhm.lhm_dir` (`/content/third_party/LHM`), `conda_root` (`/content/miniconda3`), `model_name` (`LHM-MINI`), and `metadata_json` (`outputs/stage1_lhm/stage1_metadata.json`).
* **`src/stage1_baseline_lhm.py`**: Orchestrates LHM (`3DAIGC/LHM-MINI`) in isolated `env_lhm` subprocess:
  * Polls `nvidia-smi` in a background thread (`SubprocessVRAMMonitor`) to capture true child-process peak VRAM on T4.
  * Inspects `LHM/inference_mesh.sh` at runtime (`inspect_inference_mesh_script`) before passing `$2` (staged single-image folder) so no undocumented flags are hallucinated.
  * Snapshots mesh files before/after execution (`snapshot_mesh_files` / `discover_exported_mesh`) to resolve the upstream Verification Checkpoint: LHM `inference_mesh.sh` exports a 3DGS `.ply` point cloud (`exps/meshs/.../subject1.ply`); `convert_to_baseline_obj` copies the raw PLY to `outputs/stage1_lhm/baseline_gaussians.ply` and reconstructs a triangle mesh (`_pointcloud_to_mesh` via `cKDTree` UDF + `marching_cubes`) exported to `outputs/stage1_lhm/baseline_mesh.obj`.
  * Writes `outputs/stage1_lhm/stage1_metadata.json`, `lhm_run.log`, and updates both the Stage Execution Log and Row 1 of the Ablation Table in `report/results_summary.md`.
* **`run_pipeline.ipynb` (Cells 1.1–1.4)**: Spread across 4 focused, idempotent code cells (each wrapped in `run_with_diagnostics()` with live streamed subprocess output via `src.utils_io.run_streamed`):
  * **Cell 1.1**: Installs Miniforge3 (if missing) into `/content/miniconda3` and creates `env_lhm` (Python 3.10) using `--override-channels -c conda-forge` (bypassing Anaconda `defaults` ToS errors).
  * **Cell 1.2**: Clones `aigc3d/LHM`, installs matching `cuda-toolkit=12.1.1` + `gcc_linux-64=11.4.0` + `gxx_linux-64=11.4.0` inside `env_lhm` (fixing Colab Ubuntu 24.04 GCC 13 / glibc 2.39 `_Float32` errors with CUDA 12.1 `nvcc`), symlinks `gcc/g++/cc/c++` and `targets/x86_64-linux/include` into `env_lhm`, sets `CC`/`CXX`/`CUDAHOSTCXX`/`NVCC_PREPEND_FLAGS=-ccbin`, `PIP_NO_BUILD_ISOLATION=1`, `TORCH_CUDA_ARCH_LIST=7.5`, `FORCE_CUDA=1`, `MAX_JOBS=2`, runs `install_cu121.sh`, and verbosely builds any missing CUDA extension (`simple_knn`, `diff_gaussian_rasterization`, `pytorch3d`) before verifying imports.
  * **Cell 1.3**: Downloads & smart-extracts verified `LHM_prior_model.tar` (verifying `pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd`), downloads `arcface_resnet18.pth`, and verifies/stages an input image in `data/input/`.
  * **Cell 1.4**: Executes `run_stage1_baseline()`, verifies `outputs/stage1_lhm/baseline_mesh.obj`, and prints `report/results_summary.md`.

### Stage 2A
* **`configs/default.yaml` (updated)**: Added `stage2a_trellis.trellis_dir` (`/content/third_party/TRELLIS`), `conda_root`, `output_ply` (`outputs/stage2a_trellis/sample.ply`), and `metadata_json` (`outputs/stage2a_trellis/stage2a_metadata.json`).
* **`src/stage2a_trellis.py`**: Dual-mode orchestrator + isolated `--worker` script:
  * Worker runs inside `trellis` Conda env with `ATTN_BACKEND=xformers`, `SPCONV_ALGO=native`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; loads `microsoft/TRELLIS-image-large`, saves `sample.ply`, frees `pipeline` GPU memory before `postprocessing_utils.to_glb(simplify=0.95, texture_size=1024)` to stay `<= 15.0 GB` on T4, and exports `trellis_full.glb`.
  * Orchestrator monitors true subprocess peak VRAM via `SubprocessVRAMMonitor`, converts `trellis_full.glb` -> `outputs/stage2a_trellis/trellis_full.obj` via `trimesh`, writes `stage2a_metadata.json`, and updates `report/results_summary.md`.
* **`run_pipeline.ipynb` (Cells 2A.1–2A.3)**:
  * **Cell 2A.1**: Creates isolated `trellis` env (Python 3.10, `cuda-toolkit=11.8.0`, `gcc_linux-64=11.4.0`, `gxx_linux-64=11.4.0`, `torch==2.4.0+cu118`).
  * **Cell 2A.2**: Clones `microsoft/TRELLIS` (`--recurse-submodules`), runs `setup.sh --basic --xformers --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast` (no `--flash-attn`, T4 `sm_75`, `PIP_BUILD_ISOLATION=0`), explicitly installs `xformers==0.0.27.post2` (cu118), `kaolin` (torch-2.4.0_cu118), and `nvdiffrast` (`--no-build-isolation`) if `setup.sh` skips `2.4.0+cu118`, and verifies imports.
  * **Cell 2A.3**: Runs `run_stage2a_trellis()`, verifies `trellis_full.glb` and `trellis_full.obj`, and prints `report/results_summary.md`.

### Stage 2B
* **`configs/default.yaml` (updated)**: Populated verified `caizhongang/SMPLer-X` GitHub & HF repo, `smplerx_dir`, `model_name: smpler_x_s32`, Faster R-CNN detector URL, `output_raw_smplx`, `output_inner_body`, `alignment_transform`, and `metadata_json`.
* **`src/stage2b_smplerx.py`**: Stages input image as `000001.jpg`, runs `main/inference.py --pretrained_model smpler_x_s32 --save_mesh` in isolated `smplerx` Conda env (monitored by `SubprocessVRAMMonitor`), globs exported mesh/params, and aligns raw SMPL-X inside `trellis_full.obj` via centroid/height normalization, exhaustive 24-orientation SO(3) axis-flip search, and 35-iter trimmed Umeyama ICP (70% closest correspondences). Exports `inner_body.obj`, `alignment_transform.json`, `stage2b_metadata.json`, and updates `report/results_summary.md`.
* **`run_pipeline.ipynb` (Cells 2B.1–2B.4)**:
  * **Cell 2B.1**: Creates `smplerx` env (Python 3.8, `torch==1.12.0+cu113`, `mmcv-full==1.7.1`, `numpy<1.24`).
  * **Cell 2B.2**: Clones `caizhongang/SMPLer-X`, installs `requirements.txt` and `main/transformer_utils` (`-e .`).
  * **Cell 2B.3**: Downloads `smpler_x_s32.pth.tar` (HF) + Faster R-CNN detector, and links SMPL-X body models from Stage 1's `LHM/pretrained_models/human_model_files/`.
  * **Cell 2B.4**: Runs `run_stage2b_smplerx()`, verifies `inner_body.obj` & `alignment_transform.json`, and prints `report/results_summary.md`.

### Stage 2C
* **`configs/default.yaml` (updated)**: Added `sam2_dir`, `conda_root`, `sam2_model_cfg` (`configs/sam2.1/sam2.1_hiera_t.yaml`), `sam2_checkpoint_url`, `metadata_json`, and tuned SDF solver weights (`lambda_reg: 0.05`, `lambda_lap: 0.25`, `step_size: 0.35`, `target_penetration_pct: 1.0`).
* **`src/stage2c_disentangle.py`**: Dual-mode orchestrator + isolated `--sam2-worker`:
  * Step 1 (`_run_sam2_worker`): Runs `sam2.1_hiera_tiny.pt` in `env_sam2` under `torch.inference_mode()` + `torch.autocast("cuda", dtype=torch.float16)` (T4 adaptation) -> `outputs/stage2c_disentangle/garment_mask.png`.
  * Step 2 (`project_mask_to_garment_mesh`): Projects `trellis_full.obj` onto `garment_mask.png` and extracts outer-garment faces -> `outputs/stage2c_disentangle/garment_layer.obj`.
  * Step 3 (`solve_sdf_penetration`): Computes outward-oriented SDF penetration on `inner_body.obj` against `garment_layer.obj` and runs vectorized gradient descent (SDF penalty + L2 reg + differential Laplacian smoothness) until penetration `< 1.0%` -> `outputs/stage2c_disentangle/inner_body_opt.obj` + `stage2c_metadata.json` + `report/results_summary.md`.
* **`run_pipeline.ipynb` (Cells 2C.1–2C.3)**:
  * **Cell 2C.1**: Creates `env_sam2` (Python 3.10, `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121`).
  * **Cell 2C.2**: Clones `facebookresearch/sam2`, installs with `SAM2_BUILD_CUDA=0`, downloads `sam2.1_hiera_tiny.pt`, and verifies imports.
  * **Cell 2C.3**: Runs `run_stage2c_disentangle()`, asserts penetration `< 1.0%`, and prints `report/results_summary.md`.

### Stage 3
* **`src/evaluate.py`**: Headless software orthographic renderer (`render_mesh_orthographic`, zero EGL/OpenGL issues) + full Problem Statement 1 evaluation suite:
  * Computes **Silhouette IoU** (vs. GrabCut+SAM 2 foreground mask), **2D Landmark Reprojection Error** (9 normalized anatomical landmarks), **Multi-View Identity Similarity** (Eq. 1 across yaw angles `[-30, -15, 15, 30]` deg using frozen ResNet-18 / `arcface_resnet18.pth`), and re-verified **Cloth-Body Penetration Rate (%)**.
  * Includes optional 3D GT hook (`evaluate_against_3d_gt`: Chamfer, point-to-surface, normal error).
  * Aggregates Peak VRAM & runtime across all stage metadata JSONs, populates all 3 rows of the Ablation Table in `report/results_summary.md`, writes `report/eval_metrics.json`, and saves a 5-panel visual comparison grid to `report/ablation_renders.png`.
* **`run_pipeline.ipynb` (Cell 3.1)**: Runs `run_stage3_evaluation()` wrapped in `run_with_diagnostics()`, asserts `< 1.0%` penetration, `<= 15.0 GB` VRAM, `< 20.0 min` total runtime, prints `report/results_summary.md`, and displays `report/ablation_renders.png` inline.

### Checkpoint A (Fixes 1–4)
* **Fix 1 (`src/utils_io.py`, `src/stage1_baseline_lhm.py`, `src/stage2a_trellis.py`, `src/batch_evaluate.py`)**: Diagnosed 4/11 Stage 1 failures (`subject4, 6, 7, 9`) as **AVIF images renamed to `.jpg`** (and `subject1.jpg` as WebP). Added `load_rgb_image_safe()` / `save_sanitized_image()` (PIL + `ffmpeg` fallback + EXIF transpose + `<=1280px` cap) across all stages; Stage 1 now stages clean RGB PNGs and archives `lhm_run_<subject>.log`; `batch_evaluate.py` archives all stage logs in `finally:` even on failure.
* **Fix 2 (`src/stage2b_smplerx.py`)**: Breaks 180° front/back symmetry using SMPL-X nose-to-head-center front vector vs. TRELLIS front vector (2D silhouette IoU + foot protrusion), locks rotations strictly to front hemisphere (`dot > 0.5`), canonicalizes BOTH `inner_body.obj` and `trellis_aligned.obj` into a unified `+Y up, +Z front, +X right` frame, and centers SMPL-X torso Z-midpoint inside TRELLIS torso Z-bounds (preventing back/buttocks protrusion).
* **Fix 3 (`src/stage2c_disentangle.py`)**: Derives structured 2D SAM 2 prompts (`build_sam2_prompts_from_inner_body`) from projected `inner_body.obj`, cleans `garment_mask.png` (`_clean_garment_mask`), and retains both front `+Z` and back `-Z` faces in `project_mask_to_garment_mesh` (with 2px boundary dilation).
* **Fix 4 (`src/stage2c_disentangle.py`, `src/evaluate.py`)**: Non-destructive 3-phase solver: strictly freezes uncovered SMPL-X anatomy (head/neck, hands, feet = `0.0 cm`), smoothly inflates `garment_layer.obj` (`<= 4.5 cm` with Laplacian + edge regularization), then smoothly tucks only hidden garment-covered inner-body vertices (`~freeze_mask`) with stronger Laplacian smoothing until penetration `< 1.0%`.

### Checkpoint B (Fixes 5–7 + Final Visual Polish)
* **Fix 5 (UV Texture Preservation, Midpoint Subdivision & Pure-NumPy Z-Buffered UV Rasterizer)**: Stage 2B exports textured `trellis_aligned.glb`; Stage 2C projects face centroids strictly onto the full foreground person's 2D bbox inside non-dilated `garment_mask.png` (bounded neck-to-hem to eliminate hair/shoe leaks), removes `<2%` face islands, applies 1 pass of UV-preserving midpoint subdivision (`_subdivide_textured_mesh`) to prevent flat-triangle chording, and preserves 1024×1024 UV textures through in-place vertex updates; `src/evaluate.py :: render_mesh_orthographic` uses a true per-pixel float32 Z-buffer + barycentric UV/vertex-color rasterizer.
* **Fix 6 (Fair Apples-to-Apples LHM Baseline)**: Stage 1 parses 3DGS SH DC RGB (`_extract_3dgs_rgb_colors`) directly from binary/ASCII PLY, persists `baseline_mesh_colors.npy` + `baseline_mesh.glb`; Stage 3 lowers LHM T-pose arms (`repose_tpose_arms_to_standing`) and matches Panel 3 title dynamically to RGB availability.
* **Fix 7 (6-Panel Showcase)**: `_compose_disentangled_triptych` + `_save_ablation_figure` (`gridspec` width ratios `[1, 1, 1, 1, 1.85, 1]`) render un-squished 1:1 panels: (1) Input RGB, (2) SAM 2 Garment Mask, (3) Baseline LHM Posed (& RGB), (4) Before SDF Fix (Textured), (5) 3A Disentangled Layers (`Body | Cloth 0° | Cloth 180°`), (6) 3B Full Track B Composed (Textured, `< 1.0%` pen).

### Final Report & Visual Deliverables
* **`report/final_report.md`**: 5-page technical report structured around Problem Statement 1 rubric weights—Sections 1–2 (Baseline & 4-Env Multi-Conda Systems Engineering, 20%), Section 3 (Explicit LaTeX Mathematical Formulation for SMPL-X alignment, SAM 2 prompting/projection, and non-destructive SDF solver, 35%), Section 4 ($N=11$ Quantitative Ablations, hero grid, and explicit failure diagnosis of `subject3`, `subject4`, and `subject2`, 25%), Section 5 (Reproducibility & Modular Code Architecture, 20%), and Appendix A (full 11-row `batch_ablation_grid.png`).
* **`report/hero_ablation_grid.png`** (`3541x3190`) & **`report/failure_cases_grid.png`** (`3541x1276`): Cropped, left-labeled visual grids extracted from `report/batch_ablation_grid.png` (`subject1, 5, 8, 9, 11` hero rows; `subject3, 4` failure rows).

### V2-Checkpoint 1 (Upgrades 1–4)
* **Upgrade 1 (`configs/default.yaml`, `src/stage2a_trellis.py`)**: Reduced TRELLIS decimation `simplify: 0.95 -> 0.70` (~25k–35k triangles) and bumped `texture_size: 1024 -> 2048` with `torch.cuda.OutOfMemoryError` fallback to `1024`.
* **Upgrade 2 (`configs/default.yaml`, `src/stage2b_smplerx.py`)**: Upgraded default SMPLer-X checkpoint to `smpler_x_b32` (103M, auto-downloaded from `caizhongang/SMPLer-X` HF repo if missing, fallback to `smpler_x_s32`).
* **Upgrade 3 (`src/stage2c_disentangle.py`)**: Auto-downloads `sam2.1_hiera_base_plus.pt` (`fp16`), renders `trellis_aligned.glb` on pure-white background from 6 azimuths (`0..300°`, `512x512`) recording exact per-pixel `face_id_buf`, projects aligned SMPL-X per-view prompts, runs SAM 2 in one batch pass, applies 8-iter sparse face-adjacency MRF smoothing + `<2%` island pruning, and partitions cleanly into UV-textured `garment_layer.glb` + `non_garment_layer.glb`.
* **Upgrade 4 (`src/stage2c_disentangle.py`, `src/evaluate.py`)**: Keeps `inner_body_opt.obj` 100% un-dented (`0.0 cm` body gouging). `WatertightBodySDF` computes exact Baerentzen-Aanaes angle-weighted pseudonormal signed distance against closed SMPL-X and drapes penetrating garment vertices outward (`6 mm` clearance, Laplacian + edge regularization) until exact penetration `= 0.0%` (`< 0.5%`), synced in Stage 3.

---

## 3. Exact Data Flow & Interfaces

1. **Input**: `data/input/subject1.jpg` .. `subject11.jpg` (11 full-body RGB images; default `data/input/subject1.jpg`), shape `(H, W, 3)` `uint8`.
2. **Stage 1 (LHM -> Baseline)** *(Implemented)*:
   * Copies input to `outputs/stage1_lhm/input_staged/<name>`.
   * Invokes `bash ./inference_mesh.sh LHM-MINI [staged_dir]` in `env_lhm`; streams logs to `outputs/stage1_lhm/lhm_run.log`.
   * Exports validated Wavefront OBJ to `outputs/stage1_lhm/baseline_mesh.obj` (`V: (N, 3)`, `F: (M, 3)`) and stats to `outputs/stage1_lhm/stage1_metadata.json`.
   * Updates `report/results_summary.md`.
3. **Stage 2A (TRELLIS -> Full Clothed 3D Prior)** *(Implemented)*:
   * Input RGB -> `microsoft/TRELLIS-image-large` (`ATTN_BACKEND=xformers`, `SPCONV_ALGO=native`, `trellis` env) -> `outputs/stage2a_trellis/sample.ply` & `trellis_full.glb` -> converted via `trimesh` to `outputs/stage2a_trellis/trellis_full.obj` (`V: (N, 3)`, `F: (M, 3)`) + `stage2a_metadata.json`.
4. **Stage 2B (SMPLer-X -> Aligned Inner Body)** *(Implemented)*:
   * Stages input RGB as `outputs/stage2b_smplerx/input_frames/000001.jpg` -> `smpler_x_s32` (`smplerx` env) -> `raw_smplx.obj` -> 24-orientation SO(3) axis-flip + trimmed Umeyama ICP against `trellis_full.obj` -> `outputs/stage2b_smplerx/inner_body.obj` (`V: (N, 3)`, `F: (M, 3)`) & `alignment_transform.json`.
5. **Stage 2C (SAM 2 + SDF Solver -> Disentangled Layers)** *(Implemented)*:
   * Input RGB -> `sam2.1_hiera_tiny.pt` (`env_sam2`, `fp16`) -> `outputs/stage2c_disentangle/garment_mask.png` -> 2D-to-3D projection -> `garment_layer.obj` -> SDF inward offset solver (`< 1.0%` penetration) -> `inner_body_opt.obj` & `stage2c_metadata.json`.
6. **Stage 3 (Evaluation -> Report)** *(Implemented)*:
   * Reads Stages 1–2C meshes + metadata JSONs -> writes 3-row Ablation Table in `report/results_summary.md`, `report/eval_metrics.json`, and `report/ablation_renders.png`.

---

## 4. Exact Function Index (Verified Line Numbers)

### `src/utils_io.py`
* `load_config (L41-L50)`, `ensure_dir (L53-L57)`, `_try_import_torch (L60-L67)`
* `get_gpu_vram_stats (L70-L93)`, `clear_gpu_memory (L96-L103)`
* `StageProfiler (L106-L179)`, `update_results_markdown (L223-L288)`, `run_with_diagnostics (L334-L375)`, `run_streamed (L378-L407)`
* `load_rgb_image_safe (L410-L475)`, `save_sanitized_image (L478-L492)` — AVIF/WebP/EXIF-safe RGB image decoder (`PIL` + `ffmpeg` fallback + `<=1280px` cap).

### `src/stage1_baseline_lhm.py`
* `SubprocessVRAMMonitor (L39-L88)`, `resolve_input_image (L91-L115)`, `build_isolated_env (L118-L133)`
* `inspect_inference_mesh_script (L136-L151)`, `snapshot_mesh_files (L154-L166)`, `discover_exported_mesh (L169-L211)`
* `_extract_3dgs_rgb_colors (L214-L292)`, `_pointcloud_to_mesh (L295-L375)`, `convert_to_baseline_obj (L378-L455)` (exports `.obj`, `.glb`, `baseline_mesh_colors.npy`), `run_stage1_baseline (L458-L610)`, `main (L613-L631)`

### `src/stage2a_trellis.py`
* `_run_trellis_worker (L40-L135)` (OOM fallback 2048->1024), `convert_glb_to_obj (L138-L174)`, `run_stage2a_trellis (L177-L317)`, `main (L320-L360)`

### `src/stage2b_smplerx.py`
* `stage_single_frame_input (L49-L61)`, `discover_smplerx_params (L64-L74)`, `_generate_canonical_rotations (L77-L89)`
* `_quick_fg_mask_from_image (L158-L186)`, `_project_points_2d_mask (L189-L218)`, `_mask_iou (L221-L226)`
* `_estimate_smplx_front_vector (L229-L255)`, `_estimate_trellis_front_vector (L258-L305)`
* `align_smplx_to_trellis (L308-L588)`, `run_stage2b_smplerx (L591-L893)` (auto-downloads `smpler_x_b32`), `main (L896-L914)`

### `src/stage2c_disentangle.py`
* `_clean_garment_mask (L58-L76)`, `_rotate_y_axis (L79-L92)`, `_extract_uv_appearance (L95-L122)`
* `_render_trellis_view_with_face_ids (L125-L238)`, `build_view_prompts_from_inner_body (L241-L343)`, `_run_sam2_worker (L346-L460)` (batch manifest)
* `_subdivide_textured_mesh (L463-L504)`, `partition_trellis_multiview_graphcut (L507-L643)` (`garment_layer` + `non_garment_layer`)
* `_build_uniform_laplacian (L646-L662)`, `_extract_unique_edges (L665-L673)`, `_closest_point_on_triangles_batch (L676-L753)`
* `WatertightBodySDF (L756-L892)`, `compute_cloth_penetration_rate (L895-L915)`, `solve_sdf_penetration (L918-L1053)`
* `_resolve_sam2_checkpoint (L1056-L1089)`, `run_stage2c_disentangle (L1092-L1331)`, `main (L1334-L1372)`

### `src/evaluate.py`
* `_load_trimesh (L40-L52)`, `extract_foreground_mask (L55-L115)`, `_extract_mesh_appearance (L134-L164)`, `repose_tpose_arms_to_standing (L167-L220)`
* `render_mesh_orthographic (L223-L358)` (65k face cap, Z-buffered UV rasterizer)
* `compute_silhouette_iou (L381-L389)`, `compute_landmark_reprojection_error (L444-L451)`, `compute_multiview_identity_similarity (L477-L539)`
* `evaluate_against_3d_gt (L542-L567)`, `_compose_disentangled_triptych (L577-L607)`, `_save_ablation_figure (L610-L657)`, `run_stage3_evaluation (L660-L963)`, `main (L966-L980)`

### `src/batch_evaluate.py`
* `_natural_sort_key (L40-L43)`, `list_input_subjects (L46-L72)`, `_archive_subject_outputs (L75-L102)`, `_archive_stage_logs (L105-L116)`
* `_run_single_subject (L119-L147)`, `_mean_std (L150-L162)`, `_build_batch_markdown (L165-L235)`, `_stack_ablation_gallery (L238-L267)`
* `run_batch_evaluation (L270-L385)`, `main (L388-L406)`
