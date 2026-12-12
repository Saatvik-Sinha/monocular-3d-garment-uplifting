# Software Blueprint: Monocular 3D Human Uplifting — Track B (Garment Disentanglement)

> **Scope:** Problem Statement 1 only (Monocular 3D Human Uplifting with Track B: Garment Disentanglement).  
> **Source of Truth:** Built strictly from verified technical specifications. Any detail marked as unspecified in upstream documentation is explicitly flagged as a **Verification Checkpoint**—do not hallucinate undocumented CLI flags, URLs, or file extensions.

---

## 1. Mandatory Operating Rules & Hardware Constraints

### 1.1 Hardware & Runtime Budget
* **Zero Local GPU (STRICT PROHIBITION):** The local development machine is **CPU-only**. The coding agent is **explicitly forbidden** from running PyTorch/CUDA model inference, downloading multi-gigabyte checkpoints, or executing GPU pipelines locally. Local execution is restricted to lightweight syntax checks (`py_compile`), YAML parsing, and static verification.
* **Target Cloud GPU:** Google Colab Free Tier — **NVIDIA T4 (16 GB VRAM, Turing architecture)**.
* **Total Runtime Budget:** **$< 20\text{ minutes}$** end-to-end (Stage 1 Baseline + Stage 2A/2B/2C Track B + Stage 3 Evaluation).
* **Peak VRAM Cap:** **$\le 15.0\text{ GB}$** at all times.
  * Enforce `fp16` precision where supported (never `bfloat16` on T4, as Turing lacks hardware `bfloat16` acceleration).
  * Enforce `torch.cuda.empty_cache()` and `gc.collect()` between stages, and isolate heavy models in separate subprocesses so GPU memory is fully reclaimed by the OS upon process exit.

### 1.2 Environment Isolation Mandate (PyTorch / CUDA Conflict Mitigation)
The four upstream repositories have mutually incompatible PyTorch/CUDA requirements and **cannot share a single Python environment**:

| Model | Verified Python / PyTorch / CUDA | Isolation Strategy |
| :--- | :--- | :--- |
| **LHM** | Python 3.10, CUDA 11.8 or 12.1 | Dedicated Conda/venv (`env_lhm`) invoked via subprocess |
| **TRELLIS** | Python $\ge 3.8$, PyTorch 2.4.0 + CUDA 11.8 (or 12.2) | Dedicated Conda env (`trellis`) invoked via subprocess |
| **SMPLer-X** | Python 3.8, PyTorch 1.12.0 + CUDA 11.3, `mmcv-full==1.7.1` | Dedicated Conda env (`smplerx`) invoked via subprocess |
| **SAM 2** | Python $\ge 3.10$, PyTorch $\ge 2.5.1$, `torchvision>=0.20.1` (CUDA 12.1/12.4) | Dedicated Conda/venv (`env_sam2`) invoked via subprocess |

* **Disk-Based Handoff:** Every stage reads its inputs from `outputs/` and writes standardized artifacts (`.obj`, `.png`, `.npz`, `.json`) to `outputs/` before exiting. The orchestrator (`run_pipeline.ipynb`) invokes each stage in its isolated environment via subprocess.

### 1.3 Living `CONTEXT.md` Rule (Strictly $< 2,500$ Words)
After creating or editing **ANY** file, the coding agent **MUST** update `CONTEXT.md` while keeping the entire file **under 2,500 words**. `CONTEXT.md` must always contain:
1. **What was built and why** (concise architectural rationale per file).
2. **Exact data flow and tensor/mesh interfaces** (file paths, shapes, coordinate spaces, vertex/face conventions).
3. **Exact function names with line numbers** (e.g., `src/utils_io.py :: log_vram_and_time (L42-L78)`).
4. **Current stage status** (Completed / Ready for Colab Test / Blocked on Error) so the file can be handed to a teammate or pasted into an external chat model for surgical 40-line snippet fixes.

### 1.4 Incremental Build & Colab Test-Gate Protocol (MANDATORY STOP-AND-WAIT)
* Build strictly **one stage at a time**: `Stage 0` $\rightarrow$ `Stage 1` $\rightarrow$ `Stage 2A` $\rightarrow$ `Stage 2B` $\rightarrow$ `Stage 2C` $\rightarrow$ `Stage 3`.
* **Incremental Colab Notebook:** Create `run_pipeline.ipynb` in **Stage 0**. Append a runnable test cell for each new stage immediately as soon as that stage is coded—do **not** wait until Stage 3.
* **Mandatory Stop Output:** Immediately after finishing a stage, updating `run_pipeline.ipynb`, and updating `CONTEXT.md`, the agent **MUST** print a short **"HOW TO TEST THIS STAGE ON COLAB"** checklist containing:
  1. Exact `git pull` command.
  2. Exact Colab cell number/title to execute.
  3. Expected runtime and peak VRAM.
  4. Exact output file path or metric threshold that proves the stage passed.
* **STOP immediately** after printing the checklist. Wait for the user to test on Colab and reply `continue` (or paste a `=== DIAGNOSTIC BLOCK ===` error) before touching the next stage.

---

## 2. Repository Structure & File Scaffold

```text
project_root/
├── plan.md                      # This blueprint
├── CONTEXT.md                   # Living state (< 2,500 words), updated on every edit
├── requirements.txt             # Pinned lightweight orchestrator/evaluation dependencies
├── run_pipeline.ipynb           # Master Colab notebook (created in Stage 0, expanded per stage)
├── configs/
│   └── default.yaml             # Paths, T4 flags, model checkpoints, penetration thresholds
├── data/
│   └── input/                   # Input RGB image(s)
├── outputs/
│   ├── stage1_lhm/              # baseline_mesh.obj, renders, LHM logs
│   ├── stage2a_trellis/         # trellis_full.glb, trellis_full.obj, sample.ply
│   ├── stage2b_smplerx/         # smplerx params, aligned inner_body.obj
│   └── stage2c_disentangle/     # garment_mask.png, garment_layer.obj, inner_body_opt.obj
├── report/
│   └── results_summary.md       # Auto-updated metrics, VRAM, runtime, and 3-row ablation table
└── src/
    ├── utils_io.py              # Stage 0: VRAM/timer logger, markdown updater, diagnostic wrapper
    ├── stage1_baseline_lhm.py   # Stage 1: LHM wrapper -> baseline_mesh.obj
    ├── stage2a_trellis.py       # Stage 2A: TRELLIS wrapper -> trellis_full.obj
    ├── stage2b_smplerx.py       # Stage 2B: SMPLer-X wrapper + alignment -> inner_body.obj
    ├── stage2c_disentangle.py   # Stage 2C: SAM 2 2D->3D projection + SDF penetration solver
    └── evaluate.py              # Stage 3: Metrics + 3-row ablation table generator
```

---

## 3. Verified Upstream Specifications & T4 Adaptations

### 3.1 LHM (Stage 1 — Baseline)
* **Clone:** `git clone https://github.com/aigc3d/LHM.git && cd LHM` (or SSH `git@github.com:aigc3d/LHM.git`).
* **Install (Python 3.10, CUDA 11.8 / 12.1):**
  * CUDA 11.8: `pip install rembg && sh ./install_cu118.sh`
  * CUDA 12.1: `sh ./install_cu121.sh`
* **Checkpoints (Hugging Face, `cache_dir='./pretrained_models/huggingface'`):**
  * **T4 Mandatory Choice:** `3DAIGC/LHM-MINI` (2 BH-T layers, specifically released for 16 GB GPUs). *(Larger variants `3DAIGC/LHM-500M-HF` and `3DAIGC/LHM-1B-HF` require 18–24 GB VRAM in standard pipelines).*
  * **Prior Model Weights:** Extract `LHM_prior_model.tar` into `./pretrained_models/` (`dense_sample_points`, `gagatracker`, `human_model_files`, `sam2`, `sapiens`, `voxel_grid`, `arcface_resnet18.pth`, `BiRefNet-general-epoch_244.pth`). *(Note: Download URL was redacted in source notes—user must supply/verify the archive link on Colab).*
  * **Evaluation Metric Weights:** `wget https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LHM/arcface_resnet18.pth`.
* **Entrypoints:**
  * Mesh export: `bash ./inference_mesh.sh ${MODEL_NAME}`
  * Animation: `bash ./inference.sh ${MODEL_NAME} ${IMAGE_PATH_OR_FOLDER} ${MOTION_SEQ}`
  * Low-VRAM pipeline (14 GB): `python ./app_motion_ms.py [--model_name LHM-MINI]`
* **T4 Optimization & Pitfalls:**
  * Never run standard `app_motion.py` ($\ge 24\text{ GB}$ VRAM). Use `LHM-MINI` and/or `app_motion_ms.py`.
  * No explicit `--fp16`, `--bf16`, or `empty_cache` CLI flags are documented.
  * **Verification Checkpoint:** `LHM-Readme.pdf` does not specify the exact mesh file extension exported by `inference_mesh.sh`. Stage 1 must inspect the output directory and convert/export to `outputs/stage1_lhm/baseline_mesh.obj`.

### 3.2 TRELLIS (Stage 2A — Diffusion 3D Prior)
* **Clone:** `git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git && cd TRELLIS`
* **Install (Linux, Python $\ge 3.8$, PyTorch 2.4.0 + CUDA 11.8 or 12.2):**
  * **T4 Mandatory Modification:** Omit `--flash-attn` (unsupported on Turing/T4):
    ```bash
    export PATH=/usr/local/cuda-11.8/bin:$PATH
    . ./setup.sh --new-env --basic --xformers --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast
    ```
* **Checkpoint:** `microsoft/TRELLIS-image-large` (1.2B params; includes all VAEs).
* **Python Entrypoint:**
  ```python
  import os
  os.environ["ATTN_BACKEND"] = "xformers"
  os.environ["SPCONV_ALGO"] = "native"
  # Load pipeline & run on PIL.Image
  pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
  pipeline.cuda()
  outputs = pipeline.run(image, seed=1)
  glb = postprocessing_utils.to_glb(
      outputs["gaussian"], outputs["mesh"], simplify=0.95, texture_size=1024
  )
  glb.export("outputs/stage2a_trellis/trellis_full.glb")
  ```
* **Coordinate Space:** Sparse 3D voxel grid $N=64$ ($\mathbf{p}_i \in \{0, 1, \dots, 63\}^3$), upsampled to $256^3$ for FlexiCubes mesh extraction.
* **T4 Optimization & Pitfalls:** Minimum requirement is 16 GB VRAM. `ATTN_BACKEND=xformers` and `SPCONV_ALGO=native` are mandatory. Convert `.glb` to `outputs/stage2a_trellis/trellis_full.obj` via `trimesh`.

### 3.3 SMPLer-X (Stage 2B — Inner Body Prior)
* **Clone:** **Verification Checkpoint** — Exact `git clone` URL is not printed in `SMPLerX-Readme.pdf` (references Homepage, HuggingFace, and MMHuman3D). The Stage 2B Colab cell must accept a configurable `SMPLERX_REPO_URL` in `configs/default.yaml`.
* **Install (Conda, Python 3.8, PyTorch 1.12.0 + CUDA 11.3):**
  ```bash
  conda create -n smplerx python=3.8 -y && conda activate smplerx
  conda install pytorch==1.12.0 torchvision==0.13.0 torchaudio==0.12.0 cudatoolkit=11.3 -c pytorch -y
  pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12.0/index.html
  pip install -r requirements.txt
  cd main/transformer_utils && pip install -v -e . && cd ../..
  ```
* **Checkpoints (`SMPLer-X/pretrained_models/` & `common/utils/human_model_files/`):**
  * **T4 Mandatory Choice:** `smpler_x_s32.pth.tar` (32M) or `smpler_x_b32.pth.tar` (103M) instead of `l32` (327M) / `h32` (662M).
  * Backbone/Detector: `vitpose_{small,base}.pth`, `faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth`, `mmdet_faster_rcnn_r50_fpn_coco.py`.
  * Body Models: `SMPLX_NEUTRAL.npz`, `SMPLX_MALE.npz`, `SMPLX_FEMALE.npz`, `SMPLX_NEUTRAL.pkl`, `SMPLX_to_J14.pkl`, `MANO_SMPLX_vertex_ids.pkl`, `SMPL-X__FLAME_vertex_ids.npy`.
* **Entrypoints:**
  * Inference: `cd main && sh slurm_inference.sh {VIDEO_FILE} {FORMAT} {FPS} {PRETRAINED_CKPT}` (for a single RGB image, package as a 1-frame video or frame directory; internally cropped by whole-body bbox and resized to $(H, W) = (512, 384)$).
  * Overlay: `cd main && python render.py --data_path {DIR} --seq {NAME} --image_path {DIR}/{NAME} --render_biggest_person False`
* **Outputs:** Saved to `SMPLer-X/demo/results/`: SMPL-X parameters ($\theta \in \mathbb{R}^{55 \times 3}$, $\beta \in \mathbb{R}^{10}$, $\psi \in \mathbb{R}^{10}$) and mesh overlay.
* **Verification Checkpoint:** Exact `.npz`/`.obj`/`.pkl` filenames in `demo/results/` are not specified in `SMPLerX-Readme.pdf`. Stage 2B must glob `demo/results/` to locate the exported mesh/params.

### 3.4 SAM 2 (Stage 2C — 2D Garment Segmentation)
* **Clone & Install (Python $\ge 3.10$, `torch>=2.5.1`, `torchvision>=0.20.1`):**
  ```bash
  git clone https://github.com/facebookresearch/sam2.git && cd sam2 && pip install -e .
  ```
  *(Ignore `Failed to build the SAM 2 CUDA extension` if it occurs; it only affects optional `cc_torch` post-processing).*
* **Checkpoints (`cd checkpoints && ./download_ckpts.sh && cd ..`):**
  * **T4 Mandatory Choice:** `sam2.1_hiera_tiny.pt` (38.9M) or `sam2.1_hiera_small.pt` (46M).
* **Python Entrypoint:**
  ```python
  predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))
  predictor.set_image(rgb_image)  # internally resized to 1024x1024
  masks, _, _ = predictor.predict(point_coords=..., box=...)
  ```
* **T4 Adaptation:** Replace official `torch.autocast("cuda", dtype=torch.bfloat16)` with `torch.autocast("cuda", dtype=torch.float16)` under `torch.inference_mode()`. Serialize resulting mask to `outputs/stage2c_disentangle/garment_mask.png`.

---

## 4. Stage-by-Stage Pipeline Architecture

### Stage 0: Scaffold, Utilities, `CONTEXT.md`, and Initial `run_pipeline.ipynb`
* **Deliverables:**
  1. Directory scaffold (`configs/`, `data/input/`, `outputs/`, `report/`, `src/`).
  2. `requirements.txt` (pinned orchestrator/mesh/eval libraries: `trimesh`, `pyyaml`, `numpy`, `scipy`, `pillow`, `imageio`, `matplotlib`).
  3. `configs/default.yaml` (all paths, T4 flags, checkpoint names, penetration threshold `< 1.0%`, runtime/VRAM budgets).
  4. `src/utils_io.py`:
     * `StageProfiler`: Context manager logging wall-clock runtime (seconds) and peak GPU VRAM (GB via `torch.cuda.max_memory_allocated()`, with CPU fallback) + `torch.cuda.empty_cache()` on exit.
     * `update_results_markdown()`: Appends/updates structured rows in `report/results_summary.md`.
     * `run_with_diagnostics(stage_name, fn, *args, **kwargs)`: Wraps execution in `try/except` and prints a standardized `=== DIAGNOSTIC BLOCK ===` containing:
       * Stage Name
       * File Path, Function Name, Line Number (extracted from `traceback.extract_tb`)
       * Full Traceback & Current Metrics / Peak VRAM
  5. `run_pipeline.ipynb`: Initial Colab notebook with Cell 0 (Git clone/pull, GPU check `nvidia-smi`, environment verification, and Stage 0 smoke test).
  6. `CONTEXT.md`: Initial living state ($< 2,500$ words).
* **Colab Test-Gate:** Verify `nvidia-smi` shows T4 (16 GB), `StageProfiler` logs cleanly, and `=== DIAGNOSTIC BLOCK ===` formats a deliberate test exception.

### Stage 1: Baseline — LHM Monocular Reconstruction
* **Script:** `src/stage1_baseline_lhm.py`
* **Data Flow:**
  * Input: Single RGB image $I \in \mathbb{R}^{H \times W \times 3}$ from `data/input/`.
  * Execution: Invokes LHM (`3DAIGC/LHM-MINI`, low-VRAM mode) in isolated `env_lhm` subprocess.
  * Output: Exports `outputs/stage1_lhm/baseline_mesh.obj`.
  * Logging: Records peak VRAM, runtime, and initial baseline metrics to `report/results_summary.md`.
* **Colab Notebook Update:** Append Stage 1 setup + execution cell wrapped in `try/except` diagnostic block.

### Stage 2A: Diffusion 3D Prior — TRELLIS
* **Script:** `src/stage2a_trellis.py`
* **Data Flow:**
  * Input: Same RGB image $I$ (loaded as `PIL.Image`).
  * Execution: Invokes `microsoft/TRELLIS-image-large` in isolated `trellis` subprocess with `ATTN_BACKEND=xformers` and `SPCONV_ALGO=native`.
  * Post-processing: `postprocessing_utils.to_glb(outputs['gaussian'], outputs['mesh'], simplify=0.95, texture_size=1024)` $\rightarrow$ convert `.glb` to `outputs/stage2a_trellis/trellis_full.obj`.
  * Logging: Peak VRAM ($\le 15\text{ GB}$), runtime, vertex/face counts.
* **Colab Notebook Update:** Append Stage 2A setup + execution cell.

### Stage 2B: Inner Body Prior — SMPLer-X & Cross-Model Alignment
* **Script:** `src/stage2b_smplerx.py`
* **Data Flow:**
  * Input: RGB image $I$ + `outputs/stage2a_trellis/trellis_full.obj`.
  * Execution: Invokes SMPLer-X (`smpler_x_s32` or `smpler_x_b32`) in isolated `smplerx` subprocess to estimate $(\theta, \beta, \psi)$ and export raw SMPL-X body mesh.
  * **Coordinate Alignment (Addressing Unspecified Camera/BBox Conventions):** Because upstream PDFs do not document OpenCV vs. OpenGL axis conventions or TRELLIS world-space bounding-box bounds, `stage2b_smplerx.py` performs explicit 3D alignment:
    1. Normalize both meshes to centroid and unit height.
    2. Test canonical axis flips ($90^\circ$ rotations around $X/Y/Z$) maximizing 2D silhouette/bounding-box overlap with `trellis_full.obj`.
    3. Refine rigid similarity transform $(s, R, t)$ via Iterative Closest Point (ICP) on non-garment regions (head/limbs) to align the SMPL-X body inside `trellis_full.obj`.
  * Output: `outputs/stage2b_smplerx/inner_body.obj` and `alignment_transform.json`.
* **Colab Notebook Update:** Append Stage 2B setup + execution cell.

### Stage 2C: Garment Disentanglement & Penetration Solver
* **Script:** `src/stage2c_disentangle.py`
* **Data Flow:**
  * **Step 1 (2D Garment Segmentation):** Run SAM 2 (`sam2.1_hiera_tiny.pt`, `fp16`) in isolated `env_sam2` subprocess on input RGB image $I$ with garment prompt(s) $\rightarrow$ save `outputs/stage2c_disentangle/garment_mask.png`.
  * **Step 2 (2D-to-3D Projection):** Project `trellis_full.obj` vertices onto the camera view of `garment_mask.png`; label faces/vertices falling inside the outer garment mask and extract `outputs/stage2c_disentangle/garment_layer.obj`.
  * **Step 3 (Signed-Distance Penetration Solver):**
    * Compute signed distance $d(\mathbf{v}_i)$ from each vertex $\mathbf{v}_i$ of `inner_body.obj` to the surface of `garment_layer.obj` (negative = inside garment, positive = penetrating outside garment).
    * Optimize inward vertex offsets $\Delta \mathbf{v}_i$ along surface normals $\mathbf{n}_i$ minimizing:
      $$\mathcal{L}_{\text{pen}} = \sum_{i} \max\big(0, d(\mathbf{v}_i + \Delta \mathbf{v}_i) + \epsilon\big)^2 + \lambda_{\text{reg}} \sum_{i} \|\Delta \mathbf{v}_i\|_2^2 + \lambda_{\text{lap}} \mathcal{L}_{\text{Laplacian}}(\mathbf{V} + \Delta \mathbf{V})$$
    * Iterate until **cloth–body penetration rate $< 1.0\%$** (percentage of `inner_body.obj` vertices protruding outside `garment_layer.obj`).
  * Output: `outputs/stage2c_disentangle/garment_layer.obj`, `outputs/stage2c_disentangle/inner_body_opt.obj`, and penetration rate logs (before vs. after).
* **Colab Notebook Update:** Append Stage 2C setup + execution cell.

### Stage 3: Evaluation, Ablation Table & Final Colab Driver
* **Script:** `src/evaluate.py`
* **Metrics Implemented (Per Problem Statement 1 Specification):**
  * **In-the-Wild (No 3D GT):**
    1. **Silhouette IoU** (rendered mesh mask vs. foreground mask).
    2. **2D Landmark Reprojection Error**.
    3. **Identity Similarity across Rendered Views** (Eq. 1, using frozen face-recognition network $\phi$ such as ArcFace across yaw angles $\pi \in \{\pm 15^\circ, \pm 30^\circ\}$):
       $$\mathcal{L}_{\text{id}} = 1 - \cos\big(\phi(I_{\text{crop}}),\, \phi(\mathcal{R}(\hat{M}_{\text{face}}, \hat{T}, \pi))\big)$$
    4. **Cloth Penetration Rate (%)** — Target **$< 1.0\%$**.
  * **With 3D GT (Optional hook if 4D-Dress / scan is provided):** Chamfer distance, point-to-surface distance, normal error, and per-garment error (ICON/ECON protocol for bodies, official NoW script for faces).
  * **Resource Metrics:** Peak VRAM (GB) and total GPU runtime (minutes).
* **Required 3-Row Ablation Table (written to `report/results_summary.md`):**

| Method Variant | Silhouette IoU $\uparrow$ | 2D Landmark Err $\downarrow$ | Identity Sim $\uparrow$ | Penetration Rate $\downarrow$ | Peak VRAM (GB) | Runtime (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | TBD | TBD | TBD | N/A (single mesh) | $\le 15.0$ | TBD |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | TBD | TBD | TBD | TBD | $\le 15.0$ | TBD |
| **3. Full Track B (Disentangled + SDF Fix)** | TBD | TBD | TBD | **$< 1.0\%$** | $\le 15.0$ | **$< 20.0$ total** |

* **Colab Notebook Update:** Append Stage 3 evaluation cell and finalize `run_pipeline.ipynb` so every stage cell is wrapped in `try/except` printing `=== DIAGNOSTIC BLOCK ===`.

---

## 5. Grading Rubric Alignment (Problem Statement 1)

| Criterion | Weight | How This Blueprint Satisfies It |
| :--- | :---: | :--- |
| **Baseline** | 20% | Reproduces LHM (`LHM-MINI` / low-VRAM) within 16 GB T4 limits; logs peak VRAM and GPU-hours to `report/results_summary.md`. |
| **Technical Novelty & Formulation** | 35% | Combines TRELLIS 3D diffusion prior, SMPLer-X inner body prior, SAM 2 2D-to-3D garment disentanglement, and SDF-based inward offset optimization. |
| **Quantitative Benchmarking & Ablations** | 25% | Automated 3-row ablation table in `src/evaluate.py` isolating the contribution of garment disentanglement and the penetration solver ($< 1.0\%$ target). |
| **Reproducibility, Code & Presentation** | 20% | Modular repo, isolated environments, incremental `run_pipeline.ipynb` with `=== DIAGNOSTIC BLOCK ===`, and living `CONTEXT.md`. |