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
| **Batch** | Multi-Subject Benchmark (`src/batch_evaluate.py`, Cell 4.1) across all 11 subjects (`subject1.jpg`..`subject11.jpg`) | **READY FOR COLAB TEST** |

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

### Batch Evaluation (All 11 Subjects)
* **`src/batch_evaluate.py`** & **`run_pipeline.ipynb` (Cell 4.1)**: Resume-safe runner over naturally sorted `data/input/subject1.jpg`..`subject11.jpg`. Archives per-subject meshes/metrics/renders under `outputs/batch/<subject_id>/`, computes Mean +/- Std across all completed subjects, and outputs `report/batch_results_summary.md`, `report/batch_summary.json`, and `report/batch_ablation_grid.png`.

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
* `load_config (L40-L49)`, `ensure_dir (L52-L56)`, `_try_import_torch (L59-L66)`
* `get_gpu_vram_stats (L69-L92)`, `clear_gpu_memory (L95-L102)`
* `StageProfiler (L105-L178)`: `__init__ (L113-L130)`, `__enter__ (L132-L140)`, `__exit__ (L142-L166)`, `summary_dict (L168-L178)`
* `_default_results_template (L181-L191)`, `_upsert_markdown_table_row (L194-L219)`, `update_results_markdown (L222-L287)`
* `_extract_failure_location (L290-L296)`, `format_diagnostic_block (L299-L330)`, `run_with_diagnostics (L333-L374)`, `run_streamed (L377-L406)`

### `src/stage1_baseline_lhm.py`
* `SubprocessVRAMMonitor (L38-L87)`: `__init__ (L41-L46)`, `_query_used_gb (L48-L66)`, `_poll_loop (L68-L75)`, `__enter__ (L77-L81)`, `__exit__ (L83-L87)`
* `resolve_input_image (L90-L114)` — Resolves explicit arg, config default, or first image in `data/input/`.
* `build_isolated_env (L117-L132)` — Builds subprocess `PATH`/`CONDA_PREFIX` for `env_lhm`.
* `inspect_inference_mesh_script (L135-L150)` — Inspects `LHM/inference_mesh.sh` for `$2` usage.
* `snapshot_mesh_files (L153-L165)` — Snapshots existing mesh files before inference.
* `discover_exported_mesh (L168-L210)` — Locates newly exported mesh file after LHM finishes.
* `_pointcloud_to_mesh (L213-L279)` — Reconstructs a watertight triangle mesh from LHM's 3DGS `.ply` point cloud (`cKDTree` UDF + `skimage.measure.marching_cubes`, with pure-`trimesh` voxel fallback).
* `convert_to_baseline_obj (L282-L342)` — Loads discovered mesh or 3DGS PLY (`process=False`), preserves `baseline_gaussians.ply` when face-less, and exports `baseline_mesh.obj`.
* `run_stage1_baseline (L345-L487)` — End-to-end Stage 1 runner (pre-creates LHM `pretrained_models/*` subdirs, runs `inference_mesh.sh`, VRAM monitor, metadata + markdown logger).
* `main (L490-L508)` — CLI entrypoint wrapped in `run_with_diagnostics`.

### `src/stage2a_trellis.py`
* `_run_trellis_worker (L39-L114)` — Isolated worker inside `trellis` env running `TrellisImageTo3DPipeline` under `torch.no_grad()`, freeing pipeline VRAM before `to_glb`, exporting `trellis_full.glb` & `sample.ply`.
* `convert_glb_to_obj (L117-L153)` — Validates `trellis_full.glb` via `trimesh` and exports `trellis_full.obj`.
* `run_stage2a_trellis (L156-L296)` — End-to-end Stage 2A runner with `SubprocessVRAMMonitor`, metadata JSON, and markdown logging.
* `main (L299-L339)` — CLI entrypoint supporting orchestrator and `--worker` modes.

### `src/stage2b_smplerx.py`
* `stage_single_frame_input (L47-L59)` — Stages RGB image as `000001.jpg` for SMPLer-X.
* `discover_smplerx_params (L62-L72)` — Globs exported `.npz`/`.pkl` SMPL-X params.
* `_generate_canonical_rotations (L75-L87)`, `_bbox_iou_3d (L90-L105)`, `_symmetric_chamfer (L108-L116)`, `_umeyama_similarity (L119-L142)`, `_subsample_points (L145-L153)` — Pure NumPy/SciPy 3D alignment primitives.
* `align_smplx_to_trellis (L156-L312)` — Bbox-centered upright 4-yaw canonical search + height-locked trimmed Umeyama ICP (scale clamped `[0.94, 1.03]`, vertical midpoint anchored) -> `inner_body.obj` & `alignment_transform.json`.
* `run_stage2b_smplerx (L315-L565)` — End-to-end Stage 2B runner (guards optional `smpl = SMPL()`, fetches `mmdet_faster_rcnn_r50_fpn_coco.py`, patches `torchgeometry` bool inversion for PyTorch 1.12, auto-pins `yapf==0.40.1`, runs `inference.py`, `SubprocessVRAMMonitor`, ICP alignment, metadata JSON, markdown logging).
* `main (L568-L586)` — CLI entrypoint wrapped in `run_with_diagnostics`.

### `src/stage2c_disentangle.py`
* `_run_sam2_worker (L42-L123)` — Isolated SAM 2 worker in `env_sam2` (`fp16` autocast) -> `garment_mask.png`.
* `project_mask_to_garment_mesh (L126-L221)` — Front-view projection search across horizontal axes/signs onto `garment_mask.png` -> `garment_layer.obj`.
* `_build_uniform_laplacian (L224-L240)`, `_sample_oriented_garment_surface (L243-L274)` (deterministic vertices + centroids + edge midpoints), `compute_cloth_penetration_rate (L277-L301)` — SDF and sparse Laplacian primitives.
* `solve_sdf_penetration (L304-L435)` — 2-phase SDF + L2 + annealed Laplacian penetration solver with exact residual clearance polish (`< 1.0%`) -> `inner_body_opt.obj`.
* `run_stage2c_disentangle (L438-L598)` — End-to-end Stage 2C runner with `SubprocessVRAMMonitor`, metadata JSON, and markdown logging.
* `main (L601-L635)` — CLI entrypoint supporting orchestrator and `--sam2-worker` modes.

### `src/evaluate.py`
* `_load_trimesh (L39-L51)`, `extract_foreground_mask (L54-L110)`, `_rotate_y_axis (L113-L126)` — Mesh loading and foreground extraction.
* `render_mesh_orthographic (L129-L220)` — Headless painter's-algorithm RGB + silhouette renderer.
* `_crop_and_normalize_mask (L223-L240)`, `compute_silhouette_iou (L243-L251)` — Silhouette IoU metric.
* `_extract_anatomical_landmarks (L254-L303)`, `compute_landmark_reprojection_error (L306-L313)` — 2D landmark error metric.
* `_crop_face_region (L316-L336)`, `compute_multiview_identity_similarity (L339-L394)` — Multi-view identity similarity (Eq. 1).
* `evaluate_against_3d_gt (L397-L422)` — Optional 3D GT Chamfer / P2S / normal error hook.
* `_read_json_if_exists (L425-L429)`, `_save_ablation_figure (L432-L465)` — Metadata loader and 5-panel visual comparison figure.
* `run_stage3_evaluation (L468-L713)` — Populates 3-row Ablation Table, `report/eval_metrics.json`, and `report/ablation_renders.png` (locks LHM baseline to front T-pose view).
* `main (L716-L730)` — CLI entrypoint wrapped in `run_with_diagnostics`.

### `src/batch_evaluate.py`
* `_natural_sort_key (L40-L43)`, `list_input_subjects (L46-L72)` — Naturally sorted input image discovery.
* `_archive_subject_outputs (L75-L102)`, `_run_single_subject (L105-L130)` — Per-subject Stages 1–3 runner & archival to `outputs/batch/<subject_id>/`.
* `_mean_std (L133-L145)`, `_build_batch_markdown (L148-L218)`, `_stack_ablation_gallery (L221-L250)` — Aggregate Mean +/- Std tables and stacked gallery image.
* `run_batch_evaluation (L253-L368)`, `main (L371-L389)` — Resume-safe batch orchestrator & CLI entrypoint.
