# CONTEXT.md — Living Project State

> **Project:** Monocular 3D Human Uplifting — Track B (Garment Disentanglement)  
> **Target GPU:** Google Colab Free Tier NVIDIA T4 (16 GB VRAM, Turing; peak cap `<= 15.0 GB`, `fp16` only, no `bfloat16`, total runtime `< 20 min`).  
> **Local Machine Rule:** CPU-only; only `py_compile`, YAML/JSON parsing, and static checks are permitted locally.

---

## 1. Stage Status Dashboard

| Stage | Scope | Status |
| :--- | :--- | :--- |
| **Stage 0** | Scaffold, `requirements.txt`, `configs/default.yaml`, `src/utils_io.py`, `run_pipeline.ipynb` (Cell 0), `CONTEXT.md` | **COMPLETED** |
| **Stage 1** | Baseline — LHM (`3DAIGC/LHM-MINI`) -> `outputs/stage1_lhm/baseline_mesh.obj` | **READY FOR COLAB TEST** |
| **Stage 2A** | Diffusion 3D Prior — TRELLIS (`microsoft/TRELLIS-image-large`) -> `outputs/stage2a_trellis/trellis_full.obj` | **NEXT** |
| **Stage 2B** | Inner Body Prior — SMPLer-X (`smpler_x_s32`) + alignment -> `outputs/stage2b_smplerx/inner_body.obj` | PENDING |
| **Stage 2C** | Garment Disentanglement — SAM 2 (`sam2.1_hiera_tiny.pt`, `fp16`) + 2D->3D projection + SDF solver (`< 1.0%` penetration) | PENDING |
| **Stage 3** | Evaluation (`src/evaluate.py`) & 3-row Ablation Table in `report/results_summary.md` | PENDING |

---

## 2. What Was Built & Why

### Stage 0
* **Directory Scaffold** (`configs/`, `data/input/`, `outputs/{stage1_lhm,stage2a_trellis,stage2b_smplerx,stage2c_disentangle}/`, `report/`, `src/`): Empty folders tracked with `.gitkeep` for disk-based handoff across isolated Conda environments.
* **`requirements.txt`**: Lightweight orchestrator/mesh/eval packages (`trimesh`, `pyyaml`, `numpy`, `scipy`, `pillow`, `imageio`, `matplotlib`).
* **`configs/default.yaml`**: Central config for paths, T4 guardrails (`max_vram_gb: 15.0`, `use_fp16: true`, `allow_bf16: false`), isolated env names (`env_lhm`, `trellis`, `smplerx`, `env_sam2`), checkpoints, and `< 1.0%` penetration target. Flags Verification Checkpoints (`stage1_lhm.prior_model_archive_url`, `stage2b_smplerx.repo_url`).
* **`src/__init__.py`** & **`src/utils_io.py`**: CPU-safe lazy `torch` utilities (`StageProfiler`, `update_results_markdown`, `run_with_diagnostics` printing `=== DIAGNOSTIC BLOCK ===`).
* **`run_pipeline.ipynb` (Cell 0)**: Private GitHub sync via Colab Secret `GH_TOKEN`, `nvidia-smi` T4 check, `requirements.txt` install, and Stage 0 smoke test.

### Stage 1
* **`configs/default.yaml` (updated)**: Added `stage1_lhm.lhm_dir` (`/content/third_party/LHM`), `conda_root` (`/content/miniconda3`), `model_name` (`LHM-MINI`), and `metadata_json` (`outputs/stage1_lhm/stage1_metadata.json`).
* **`src/stage1_baseline_lhm.py`**: Orchestrates LHM (`3DAIGC/LHM-MINI`) in isolated `env_lhm` subprocess:
  * Polls `nvidia-smi` in a background thread (`SubprocessVRAMMonitor`) to capture true child-process peak VRAM on T4.
  * Inspects `LHM/inference_mesh.sh` at runtime (`inspect_inference_mesh_script`) before passing `$2` (staged single-image folder) so no undocumented flags are hallucinated.
  * Snapshots mesh files before/after execution (`snapshot_mesh_files` / `discover_exported_mesh`) to resolve the upstream Verification Checkpoint on mesh extension, then converts via `trimesh` to `outputs/stage1_lhm/baseline_mesh.obj`.
  * Writes `outputs/stage1_lhm/stage1_metadata.json`, `lhm_run.log`, and updates both the Stage Execution Log and Row 1 of the Ablation Table in `report/results_summary.md`.
* **`run_pipeline.ipynb` (Cells 1.1–1.4)**: Spread across 4 focused, idempotent code cells (each wrapped in `run_with_diagnostics()` with live streamed subprocess output via `_run_stream`):
  * **Cell 1.1**: Installs Miniforge3 (if missing) into `/content/miniconda3` and creates `env_lhm` (Python 3.10) using `--override-channels -c conda-forge` (bypassing Anaconda `defaults` ToS errors).
  * **Cell 1.2**: Clones `aigc3d/LHM` and installs CUDA 11.8/12.1 dependencies inside `env_lhm` (`.lhm_env_installed` stamp).
  * **Cell 1.3**: Handles optional `LHM_PRIOR_MODEL_URL`, downloads `arcface_resnet18.pth`, and verifies/stages an input image in `data/input/`.
  * **Cell 1.4**: Executes `run_stage1_baseline()`, verifies `outputs/stage1_lhm/baseline_mesh.obj`, and prints `report/results_summary.md`.

---

## 3. Exact Data Flow & Interfaces

1. **Input**: `data/input/<image>.{png,jpg,jpeg,webp}` — Single RGB image `I` `(H, W, 3)` `uint8`.
2. **Stage 1 (LHM -> Baseline)** *(Implemented)*:
   * Copies input to `outputs/stage1_lhm/input_staged/<name>`.
   * Invokes `bash ./inference_mesh.sh LHM-MINI [staged_dir]` in `env_lhm`; streams logs to `outputs/stage1_lhm/lhm_run.log`.
   * Exports validated Wavefront OBJ to `outputs/stage1_lhm/baseline_mesh.obj` (`V: (N, 3)`, `F: (M, 3)`) and stats to `outputs/stage1_lhm/stage1_metadata.json`.
   * Updates `report/results_summary.md`.
3. **Stage 2A (TRELLIS -> Full Clothed 3D Prior)** *(Next)*:
   * Input RGB -> `microsoft/TRELLIS-image-large` (`ATTN_BACKEND=xformers`, `SPCONV_ALGO=native`, `trellis` env) -> `outputs/stage2a_trellis/trellis_full.glb` -> `outputs/stage2a_trellis/trellis_full.obj`.
4. **Stage 2B (SMPLer-X -> Aligned Inner Body)**:
   * Input RGB (`512x384`) -> `smpler_x_s32.pth.tar` (`smplerx` env) -> axis-flip + ICP alignment to `trellis_full.obj` -> `outputs/stage2b_smplerx/inner_body.obj` & `alignment_transform.json`.
5. **Stage 2C (SAM 2 + SDF Solver -> Disentangled Layers)**:
   * Input RGB -> `sam2.1_hiera_tiny.pt` (`env_sam2`, `fp16`) -> `garment_mask.png` -> 2D-to-3D projection -> `garment_layer.obj` -> SDF inward offset solver (`< 1.0%` penetration) -> `inner_body_opt.obj`.
6. **Stage 3 (Evaluation -> Report)**:
   * Computes Silhouette IoU, 2D Landmark Error, Identity Sim, Penetration Rate, VRAM, Runtime -> 3-row Ablation Table in `report/results_summary.md`.

---

## 4. Exact Function Index (Verified Line Numbers)

### `src/utils_io.py`
* `load_config (L39-L48)`, `ensure_dir (L51-L55)`, `_try_import_torch (L58-L65)`
* `get_gpu_vram_stats (L68-L91)`, `clear_gpu_memory (L94-L101)`
* `StageProfiler (L104-L177)`: `__init__ (L112-L129)`, `__enter__ (L131-L139)`, `__exit__ (L141-L165)`, `summary_dict (L167-L177)`
* `_default_results_template (L180-L190)`, `_upsert_markdown_table_row (L193-L218)`, `update_results_markdown (L221-L286)`
* `_extract_failure_location (L289-L295)`, `format_diagnostic_block (L298-L329)`, `run_with_diagnostics (L332-L373)`

### `src/stage1_baseline_lhm.py`
* `SubprocessVRAMMonitor (L38-L87)`: `__init__ (L41-L46)`, `_query_used_gb (L48-L66)`, `_poll_loop (L68-L75)`, `__enter__ (L77-L81)`, `__exit__ (L83-L87)`
* `resolve_input_image (L90-L114)` — Resolves explicit arg, config default, or first image in `data/input/`.
* `build_isolated_env (L117-L132)` — Builds subprocess `PATH`/`CONDA_PREFIX` for `env_lhm`.
* `inspect_inference_mesh_script (L135-L150)` — Inspects `LHM/inference_mesh.sh` for `$2` usage.
* `snapshot_mesh_files (L153-L165)` — Snapshots existing mesh files before inference.
* `discover_exported_mesh (L168-L210)` — Locates newly exported mesh file after LHM finishes.
* `convert_to_baseline_obj (L213-L248)` — Validates & converts discovered mesh to `baseline_mesh.obj` via `trimesh`.
* `run_stage1_baseline (L251-L380)` — End-to-end Stage 1 runner, VRAM monitor, metadata + markdown logger.
* `main (L383-L401)` — CLI entrypoint wrapped in `run_with_diagnostics`.
