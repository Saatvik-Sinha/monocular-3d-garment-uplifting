# CONTEXT.md — Living Project State

> **Project:** Monocular 3D Human Uplifting — Track B (Garment Disentanglement)  
> **Target GPU:** Google Colab Free Tier NVIDIA T4 (16 GB VRAM, Turing; peak cap `<= 15.0 GB`, `fp16` only, no `bfloat16`, total runtime `< 20 min`).  
> **Local Machine Rule:** CPU-only; only `py_compile`, YAML/JSON parsing, and static checks are permitted locally.

---

## 1. Stage Status Dashboard

| Stage | Scope | Status |
| :--- | :--- | :--- |
| **Stage 0** | Scaffold, `requirements.txt`, `configs/default.yaml`, `src/utils_io.py`, `run_pipeline.ipynb` (Cell 0), `CONTEXT.md` | **READY FOR COLAB TEST** |
| **Stage 1** | Baseline — LHM (`3DAIGC/LHM-MINI`) -> `outputs/stage1_lhm/baseline_mesh.obj` | **NEXT** |
| **Stage 2A** | Diffusion 3D Prior — TRELLIS (`microsoft/TRELLIS-image-large`) -> `outputs/stage2a_trellis/trellis_full.obj` | PENDING |
| **Stage 2B** | Inner Body Prior — SMPLer-X (`smpler_x_s32`) + alignment -> `outputs/stage2b_smplerx/inner_body.obj` | PENDING |
| **Stage 2C** | Garment Disentanglement — SAM 2 (`sam2.1_hiera_tiny.pt`, `fp16`) + 2D->3D projection + SDF solver (`< 1.0%` penetration) | PENDING |
| **Stage 3** | Evaluation (`src/evaluate.py`) & 3-row Ablation Table in `report/results_summary.md` | PENDING |

---

## 2. What Was Built & Why (Stage 0)

* **Directory Scaffold** (`configs/`, `data/input/`, `outputs/{stage1_lhm,stage2a_trellis,stage2b_smplerx,stage2c_disentangle}/`, `report/`, `src/`): Created with `.gitkeep` placeholders in empty directories so Git tracks the exact disk-based handoff layout required for isolated Conda/venv subprocess execution.
* **`requirements.txt`**: Lightweight orchestrator, mesh I/O, and evaluation packages (`trimesh`, `pyyaml`, `numpy`, `scipy`, `pillow`, `imageio`, `matplotlib`) with major-version bounds compatible with Colab's preinstalled scientific stack. Heavy GPU dependencies remain isolated per stage (`env_lhm`, `trellis`, `smplerx`, `env_sam2`).
* **`configs/default.yaml`**: Single source of truth for all I/O paths, T4 hardware guards (`max_vram_gb: 15.0`, `use_fp16: true`, `allow_bf16: false`, `total_runtime_budget_min: 20.0`), isolated environment names, upstream checkpoints (`3DAIGC/LHM-MINI`, `microsoft/TRELLIS-image-large`, `smpler_x_s32.pth.tar`, `sam2.1_hiera_tiny.pt`), TRELLIS T4 flags (`attn_backend: xformers`, `spconv_algo: native`, `use_flash_attn: false`), and penetration target (`< 1.0%`). Explicitly flags two upstream Verification Checkpoints (`stage1_lhm.prior_model_archive_url` and `stage2b_smplerx.repo_url`).
* **`src/__init__.py`**: Marks `src/` as an importable Python package.
* **`src/utils_io.py`**: Shared stage utilities with lazy optional `torch` import (CPU-safe locally, CUDA-aware on Colab):
  * `StageProfiler` measures wall-clock time and peak CUDA VRAM (`torch.cuda.max_memory_allocated()`), warns if `peak_vram_gb > 15.0`, and releases memory (`gc.collect()` + `torch.cuda.empty_cache()`) on exit.
  * `update_results_markdown()` idempotently creates/updates `report/results_summary.md` with both a Stage Execution Log table and the required 3-row Ablation Table.
  * `run_with_diagnostics()` wraps stage entrypoints in `try/except` and prints a standardized `=== DIAGNOSTIC BLOCK ===` with Stage Name, File Path, Function Name, Line Number, Peak VRAM/metrics, and Full Traceback.
* **`run_pipeline.ipynb` (Cell 0)**: Colab master driver cell that authenticates via `google.colab.userdata.get('GH_TOKEN')` using `https://{token}@github.com/Saatvik-Sinha/monocular-3d-garment-uplifting.git` (with token redaction on git errors), verifies NVIDIA T4 via `nvidia-smi`, installs `requirements.txt`, and runs the Stage 0 smoke test (YAML/scaffold validation, `StageProfiler`, `update_results_markdown`, and deliberate `=== DIAGNOSTIC BLOCK ===` check).

---

## 3. Exact Data Flow & Interfaces

All heavy stages communicate via disk artifacts under `outputs/` across isolated subprocess environments:

1. **Input**: `data/input/<image>.png` — Single RGB image `I` of shape `(H, W, 3)`, `uint8`.
2. **Stage 1 (LHM -> Baseline)**:
   * Reads `data/input/<image>.png` in `env_lhm`.
   * Writes `outputs/stage1_lhm/baseline_mesh.obj` (Wavefront OBJ triangle mesh, vertices `V: (N, 3)`, faces `F: (M, 3)`).
3. **Stage 2A (TRELLIS -> Full Clothed 3D Prior)**:
   * Reads `data/input/<image>.png` as `PIL.Image` in `trellis` (`ATTN_BACKEND=xformers`, `SPCONV_ALGO=native`).
   * Sparse voxel grid `64^3` -> `256^3` FlexiCubes mesh -> `outputs/stage2a_trellis/trellis_full.glb` -> converted via `trimesh` to `outputs/stage2a_trellis/trellis_full.obj`.
4. **Stage 2B (SMPLer-X -> Aligned Inner Body)**:
   * Reads `data/input/<image>.png` (resized internally to `512x384`) in `smplerx` -> estimates SMPL-X `(theta: 55x3, beta: 10, psi: 10)`.
   * Aligns raw SMPL-X mesh to `outputs/stage2a_trellis/trellis_full.obj` via centroid/unit-height normalization, canonical 90-deg axis-flip search, and ICP similarity transform `(s, R, t)`.
   * Writes `outputs/stage2b_smplerx/inner_body.obj` and `outputs/stage2b_smplerx/alignment_transform.json`.
5. **Stage 2C (SAM 2 + SDF Solver -> Disentangled Layers)**:
   * Reads `data/input/<image>.png` in `env_sam2` (`fp16`) -> writes binary mask `outputs/stage2c_disentangle/garment_mask.png` `(H, W)`.
   * Projects `trellis_full.obj` into mask view -> extracts `outputs/stage2c_disentangle/garment_layer.obj`.
   * Optimizes inward vertex offsets on `inner_body.obj` via SDF penalty + L2 regularization + Laplacian smoothing until penetration `< 1.0%` -> writes `outputs/stage2c_disentangle/inner_body_opt.obj`.
6. **Stage 3 (Evaluation -> Report)**:
   * Reads outputs from Stages 1, 2A, 2B, 2C and updates `report/results_summary.md` via `src/utils_io.py :: update_results_markdown`.

---

## 4. Exact Function Index (Verified Line Numbers)

* `src/utils_io.py :: load_config (L39-L48)` — Loads YAML config into `dict`.
* `src/utils_io.py :: ensure_dir (L51-L55)` — Creates directory tree and returns `Path`.
* `src/utils_io.py :: _try_import_torch (L58-L65)` — Lazy optional `torch` import.
* `src/utils_io.py :: get_gpu_vram_stats (L68-L91)` — Returns CUDA allocated/reserved/peak/total GB (CPU fallback).
* `src/utils_io.py :: clear_gpu_memory (L94-L101)` — Runs `gc.collect()` + `torch.cuda.empty_cache()`.
* `src/utils_io.py :: StageProfiler (L104-L177)` — Context manager for wall-clock runtime and peak VRAM:
  * `StageProfiler.__init__ (L112-L129)`
  * `StageProfiler.__enter__ (L131-L139)`
  * `StageProfiler.__exit__ (L141-L165)`
  * `StageProfiler.summary_dict (L167-L177)`
* `src/utils_io.py :: _default_results_template (L180-L190)` — Builds initial `results_summary.md` template.
* `src/utils_io.py :: _upsert_markdown_table_row (L193-L218)` — Idempotent markdown table row insert/replace.
* `src/utils_io.py :: update_results_markdown (L221-L286)` — Updates Stage Execution Log and/or 3-row Ablation Table.
* `src/utils_io.py :: _extract_failure_location (L289-L295)` — Extracts `(file_path, func_name, line_no)` from traceback.
* `src/utils_io.py :: format_diagnostic_block (L298-L329)` — Formats `=== DIAGNOSTIC BLOCK ===` text.
* `src/utils_io.py :: run_with_diagnostics (L332-L373)` — Top-level stage wrapper printing `=== DIAGNOSTIC BLOCK ===` on error.
