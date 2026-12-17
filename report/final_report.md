# Monocular 3D Human Uplifting — Track B: Garment Disentanglement & Unseen Texture Completion

**Technical Report (Problem Statement 1 — Track B, V2 Pipeline)**  
**Target Hardware:** Google Colab Free Tier — NVIDIA Tesla T4 (16 GB VRAM, Turing `sm_75`)  
**Evaluation Suite:** $N = 11$ In-the-Wild Full-Body Subjects (`data/input/subject1.jpg`–`subject11.jpg`)

---

## Abstract

Reconstructing animatable, layered 3D clothed humans from a single monocular RGB image remains challenging due to depth ambiguity, self-occlusion, unseen back-view appearance, cluttered outdoor backgrounds, and cloth–body interpenetration. Existing single-mesh baselines such as LHM-MINI produce monolithic 3D Gaussian avatars in canonical T-pose without separating clothing from the underlying body. In this work, we design, engineer, and benchmark a modular **Track B: Garment Disentanglement (V2)** pipeline that fuses four heterogeneous foundation models—**LHM-MINI** (baseline), **TRELLIS** (`microsoft/TRELLIS-image-large`, `simplify=0.70`, 2048×2048 UV texture synthesis), **SMPLer-X** (`smpler_x_b32`, 103M-parameter expressive inner body prior), and **SAM 2** (`sam2.1_hiera_base_plus.pt`, 80.8M parameters in `fp16`)—inside four isolated Conda environments on a single free-tier **NVIDIA T4 (16 GB VRAM)** GPU.

We introduce three core technical contributions: (1) an **anatomical front-hemisphere symmetry-breaking and height/torso-centered trimmed Umeyama ICP** aligner that eliminates 180° front/back flips and depth drift between SMPLer-X and TRELLIS; (2) **Multi-View White-Background 3D SAM 2 + Mesh-Graph MRF Partitioning**, which renders `trellis_aligned.glb` on a clean white background from 6 azimuth views (`0°..300°`), prompts SAM 2 with projected SMPL-X anatomy, and back-projects visibility-weighted masks onto the 3D mesh graph to partition UV-textured `garment_layer.glb` and `non_garment_layer.glb` cleanly even under cluttered outdoor backgrounds; and (3) an **Exact Watertight SMPL-X Body-SDF Cloth Draping** solver (Baerentzen–Aanaes angle-weighted pseudonormal SDF) that smoothly drapes penetrating garment vertices outward while keeping `inner_body_opt.obj` **100% un-dented (`0.00 cm` body displacement)**. Evaluated across all **11/11** full-body subjects, our V2 pipeline operates within a **14.16 GB peak VRAM** envelope ($\le 15.0\text{ GB}$ cap) and **7.34 min/subject** mean runtime ($< 20.0\text{ min}$ budget), slashing cloth–body penetration from **$22.15\% \pm 10.59\%$** down to **$0.01\% \pm 0.02\%$** (**9/11 subjects at `0.00%`**, max `0.08%`, beating `< 1.0%` on every subject) while decisively outperforming LHM-MINI on Silhouette IoU (**$0.6989$ vs. $0.5569$**, winning on **10/11** subjects), 2D Landmark Error (**$0.0813$ vs. $0.1166$**), and Multi-View Identity Similarity (**$0.6377$ vs. $0.5729$**).

---

## 1. Baseline Reproduction & Hardware Constraints (Rubric: 20%)

### 1.1 Target Hardware & Resource Budgets
All experiments were executed on a **Google Colab Free Tier NVIDIA T4 (16 GB VRAM, Turing `sm_75`)** under strict operational budgets:
* **Peak VRAM Cap:** $\le 15.0\text{ GB}$ at all times (enforced via `fp16` precision where supported; `bfloat16` and FlashAttention are strictly disabled because Turing lacks hardware support for both).
* **End-to-End Runtime Budget:** $< 20.0\text{ minutes}$ per subject across Baseline (Stage 1) + Full Track B (Stages 2A–2C) + Evaluation (Stage 3).
* **Zero Local GPU Discipline:** Local development remained CPU-only (`py_compile`, YAML/JSON validation, PIL figure slicing), with all CUDA compilation and inference gated on Colab T4.

### 1.2 Baseline Reproduction: LHM-MINI
We reproduce **LHM (`3DAIGC/LHM-MINI`)**, the 2-layer BH-T architecture released specifically for 16 GB GPUs, invoked via `inference_mesh.sh` inside an isolated Python 3.10 / CUDA 12.1 environment (`env_lhm`). Upstream LHM exports a canonical **T-pose 3D Gaussian Splatting (3DGS)** point cloud (`*.ply` containing 0th-order spherical harmonics `f_dc_0..2`). To enable a fair, apples-to-apples evaluation against posed, textured Track B meshes without hallucinating undocumented LHM CLI flags:
1. **Surface & RGB Extraction (`src/stage1_baseline_lhm.py`):** We preserve `baseline_gaussians.ply`, parse `f_dc_0..2` directly from the binary PLY header via NumPy ($\text{RGB} = \text{clip}(0.5 + C_0 \cdot f_{\text{dc}}, 0, 1)$, $C_0 = 0.282095$), reconstruct a watertight triangle mesh via $96^3$ `cKDTree` unsigned distance field + Marching Cubes (`V=11,076, F=22,068`), and transfer nearest-neighbor RGB vertex colors to `baseline_mesh.glb` / `baseline_mesh_colors.npy`.
2. **Fair Pose Alignment (`src/evaluate.py`):** Because upstream LHM's `inference.sh` animation entrypoint requires a pre-processed multi-frame LHM motion sequence, we document this limitation explicitly and apply a smooth rigid shoulder-hinge arm-lowering transform (`repose_tpose_arms_to_standing`, lowering outstretched T-pose arms by $68^\circ$ with sigmoid blending) so Baseline Silhouette IoU, 2D Landmark Error, and RGB Identity Similarity are evaluated fairly in a standing pose.

---

## 2. Systems Engineering: Multi-Conda Isolation & Reliability (Rubric: 20%)

### 2.1 Incompatible PyTorch / CUDA Stack Orchestration
The four upstream foundation models have mutually incompatible Python, PyTorch, CUDA, and compiler requirements and cannot coexist in a single Python environment. We isolate each heavy model in its own Miniforge3 (`conda-forge`) environment and orchestrate them via disk-based artifact handoff (`outputs/`) from a lightweight master notebook (`run_pipeline.ipynb`):

| Stage & Model | Conda Env | Verified Stack | T4 / Colab Adaptation | Measured Peak VRAM | Mean Runtime |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Stage 1: LHM-MINI** | `env_lhm` | Python 3.10, PyTorch 2.3.0 + CUDA 12.1 | Conda `cuda-toolkit=12.1.1` + `gcc/g++ 11.4.0`, `sm_75`, `LHM-MINI` | **14.16 GB** | 1.99 min |
| **Stage 2A: TRELLIS** | `trellis` | Python 3.10, PyTorch 2.4.0 + CUDA 11.8 | `ATTN_BACKEND=xformers`, `SPCONV_ALGO=native`, `simplify=0.70`, `tex=2048` (OOM$\to$1024 fallback) | **10.01 GB** | ~3.55 min |
| **Stage 2B: SMPLer-X** | `smplerx` | Python 3.8, PyTorch 1.12.0 + CUDA 11.3, `mmcv-full==1.7.1` | `smpler_x_b32` (103M, auto-downloaded), `yapf==0.40.1`, `torchgeometry` bool patch | **12.45 GB** | ~0.68 min |
| **Stage 2C: SAM 2 + SDF** | `env_sam2` | Python 3.10, PyTorch 2.5.1 + CUDA 12.1 | `sam2.1_hiera_base_plus.pt` (80.8M), 6-view white-bg `fp16` autocast, `SAM2_BUILD_CUDA=0` | **1.12 GB** | ~1.13 min |
| **Stage 3: Evaluation** | Base Colab | Pure NumPy / SciPy / `trimesh` / `PIL` | 2x SSAA + studio-lit per-pixel float32 Z-buffer UV rasterizer (zero OpenGL/EGL) | **0.05 GB** | ~1.19 min |

```mermaid
flowchart LR
    I["Input RGB<br/>(load_rgb_image_safe)"] --> S1["Stage 1: LHM-MINI<br/>(env_lhm, cu121)<br/>14.16 GB"]
    I --> S2A["Stage 2A: TRELLIS<br/>(trellis, cu118, simplify=0.70)<br/>10.01 GB"]
    I --> S2B["Stage 2B: SMPLer-X b32<br/>(smplerx, cu113, 103M)<br/>12.45 GB"]
    S2A -->|"trellis_full.glb<br/>(2048px UV, ~34k F)"| S2B
    S2B -->|"inner_body.obj +<br/>trellis_aligned.glb"| S2C["Stage 2C: 6-View SAM 2 B+ fp16<br/>(env_sam2) + MRF Graph-Cut<br/>+ Watertight Body-SDF Drape"]
    S1 -->|"baseline_mesh.glb"| S3["Stage 3: 2x SSAA Studio UV<br/>Eval & 6-Panel Report<br/>0.05 GB"]
    S2C -->|"garment_layer.glb +<br/>non_garment_layer.glb +<br/>inner_body_opt.obj (0cm dent)"| S3
```

### 2.2 Key Engineering Mitigations
1. **OS-Level VRAM Reclamation & True Subprocess Profiling:** Because each model runs in a child subprocess, GPU memory is 100% reclaimed by the OS on process exit, preventing cumulative OOM across stages. A background `SubprocessVRAMMonitor` thread polls `nvidia-smi --query-gpu=memory.used` at 2 Hz to log true child-process peak VRAM (peaking at **14.16 GB** in Stage 1 and **12.45 GB** across Track B Stages 2A–2C). In Stage 2A, `to_glb()` is wrapped in a `torch.cuda.OutOfMemoryError` fallback from `texture_size=2048` to `1024` so T4 VRAM stays safely under 15.0 GB.
2. **Ubuntu 24.04 Toolchain & Disk-Cache Isolation:** Google Colab's Ubuntu 24.04 ships GCC 13 and glibc 2.39 (`_Float32` builtins), which CUDA 11.8/12.1 `nvcc` cannot parse; installing Conda `gcc/g++ 11.4.0` alongside matching `cuda-toolkit` enabled clean compilation of `pytorch3d`, `diff-gaussian-rasterization`, `simple-knn`, `diffoctreerast`, and `nvdiffrast`. Setting `PIP_NO_CACHE_DIR=1` and calling `free_colab_disk_cache()` after setup cells prevents Colab overlayfs disk-full errors (`Errno 5`) during fresh 4-environment runs.
3. **Input Image Sanitization (11/11 Reliability):** Four subjects (`subject4, 6, 7, 9`) were AVIF images renamed `.jpg` (and `subject1.jpg` was WebP). `load_rgb_image_safe()` (`PIL` + `ffmpeg` fallback + EXIF transposition + `<= 1280px` cap) guarantees **11/11 (100%)** decode reliability across every stage.

---

## 3. Mathematical Formulation & Methodology (Rubric: 35%)

### 3.1 Anatomical Front-Hemisphere Symmetry-Breaking & Trimmed Umeyama ICP (Stage 2B)
SMPLer-X (`smpler_x_b32`, 103M parameters) outputs `raw_smplx.obj` ($\mathbf{V}_{\text{src}} \in \mathbb{R}^{10475 \times 3}$) in OpenCV camera coordinates ($+X$ right, $-Y$ up, $-Z$ toward camera), while TRELLIS (`simplify=0.70`, `texture_size=2048`, e.g., $V=20{,}956, F=34{,}434$ on `subject1`) exports `trellis_full.glb` ($\mathbf{V}_{\text{tgt}}$) in glTF coordinates ($+Y$ up, unknown horizontal yaw). Naive 24-orientation Chamfer alignment suffers from upside-down flips on flared skirts and 180° front/back flips. We resolve both deterministically (`src/stage2b_smplerx.py`):
1. **Anatomical Front Vectors:** For SMPL-X, we compute the horizontal face-forward vector from the canonical nose tip vertex ($i_{\text{nose}} = 9120$) relative to the head centroid $\mathbf{c}_{\text{head}}$ (top 14% along $-Y$):
   $$\mathbf{f}_{\text{smplx}} = \frac{\Pi_{\perp y}(\mathbf{v}_{9120} - \mathbf{c}_{\text{head}})}{\|\Pi_{\perp y}(\mathbf{v}_{9120} - \mathbf{c}_{\text{head}})\|_2}$$
   For TRELLIS, we identify the camera-facing front unit vector $\mathbf{f}_{\text{trellis}}$ over $\mathbf{d} \in \{\pm \mathbf{e}_x, \pm \mathbf{e}_z\}$ using 2D foreground silhouette IoU plus the anatomical foot-protrusion cue $\mathbf{f}_{\text{foot}} = \text{normalize}(\Pi_{\perp y}(\bar{\mathbf{v}}_{\text{feet}} - \bar{\mathbf{v}}_{\text{ankles}}))$:
   $$\mathbf{f}_{\text{trellis}} = \arg\max_{\mathbf{d} \in \{\pm \mathbf{e}_x, \pm \mathbf{e}_z\}} \Big(\text{IoU}_{2\text{D}}\big(\mathcal{P}_{\mathbf{d}}(\mathbf{V}_{\text{tgt}}),\, M_{\text{fg}}\big) + 0.12\,\langle \mathbf{d}, \mathbf{f}_{\text{foot}} \rangle\Big)$$
2. **Front-Hemisphere-Locked Trimmed Umeyama ICP & Unified $+Z$ Frame:** Restricting upright rotations $R_k \in SO(3)$ to the front hemisphere ($\langle R_k \mathbf{f}_{\text{smplx}}, \mathbf{f}_{\text{trellis}} \rangle > 0.5$) and refining with 70%-trimmed correspondences $\mathcal{I}_{0.7}$ solves:
   $$(s^*, R^*, \mathbf{t}^*) = \arg\min_{s \in [0.94 s_0, 1.03 s_0],\, R \in SO(3),\, \mathbf{t} \in \mathbb{R}^3} \sum_{i \in \mathcal{I}_{0.7}} \big\|s R \mathbf{v}_i + \mathbf{t} - \mathbf{q}_{\text{nn}(i)}\big\|_2^2$$
   A shared orthogonal frame rotation $R_{\text{canon}} = [\mathbf{x}_{\text{canon}}; \mathbf{e}_y; \mathbf{f}_{\text{trellis}}]$ maps **both** `inner_body.obj` and textured `trellis_aligned.glb` into a unified right-handed frame ($+X$ right, $+Y$ up, $+Z$ front), followed by torso Z-depth centering across the 22%–62% height band (reaching `IoU=0.742, chamfer=0.0293` on `subject1`).

### 3.2 Multi-View White-Background 3D SAM 2 + Mesh-Graph MRF Partitioning (Stage 2C)
Single-view 2D SAM 2 segmentation on raw input photos is vulnerable to outdoor background clutter (`subject4` foliage) and extreme poses (`subject3`). In V2 (`src/stage2c_disentangle.py`), we lift garment segmentation into **3D multi-view canonical space**:
1. **Clean White-Background 6-View Rendering:** We render `trellis_aligned.glb` on a pure-white background (`(255,255,255)`) at $512 \times 512$ across 6 azimuths $\Theta = \{0^\circ, 60^\circ, 120^\circ, 180^\circ, 240^\circ, 300^\circ\}$ using our pure-NumPy Z-buffered UV rasterizer, recording the exact visible triangle index $F_v(u, w) \in \{-1, 0, \dots, |\mathcal{F}|-1\}$ and viewing cosine $c_v(u, w) = \max(0.15, |n_{z,v}|)$ at every pixel.
2. **Per-View SMPL-X Anatomical Prompting & Batch `fp16` SAM 2:** Projecting aligned `inner_body.obj` into each view $v \in \Theta$ with the exact same orthographic camera produces pixel-exact positive garment anchors (chest 29%, waist 42%, hips 55%, thighs 66%, snapped onto foreground pixels) and negative anchors (head top 5%, face 11%, laterally protruding hands, feet 95%, and 4 white-background corners). **`sam2.1_hiera_base_plus.pt`** (80.8M params) loads once under `torch.inference_mode()` + `torch.autocast("cuda", dtype=torch.float16)` and segments all 6 clean views, eliminating background clutter completely.
3. **Visibility-Weighted Back-Projection & Dual-Graph MRF Smoothing:** Each triangle $f \in \mathcal{F}_{\text{trellis}}$ aggregates visibility-weighted garment votes across all 6 views:
   $$p^{(0)}(f) = \frac{\sum_{v \in \Theta} \sum_{(u,w): F_v(u,w)=f} c_v(u,w)\, M_v(u,w)}{\sum_{v \in \Theta} \sum_{(u,w): F_v(u,w)=f} c_v(u,w)}$$
   We then apply $T = 8$ iterations of mean-field MRF spatial smoothing over the sparse face-adjacency matrix $A_F$ (with row-degree matrix $D_F$ and $\alpha = 0.55$):
   $$\mathbf{p}^{(t+1)} = (1 - \alpha)\,\mathbf{p}^{(t)} + \alpha\, D_F^{-1} A_F \mathbf{p}^{(t)}$$
   Thresholding $p^{(T)}(f) \ge 0.50$ within the anatomical collar-to-ankle envelope ($[0.12, 0.96]$) and pruning disconnected islands ($< 2\%$ of garment faces) yields an **exact 100% disjoint UV-preserving partition** of `trellis_aligned.glb` into:
   * `garment_layer.glb` (+ `.obj`): isolated outer garment retaining TRELLIS's 2048×2048 UV atlas and unseen 180° back-view texture completion.
   * `non_garment_layer.glb` (+ `.obj`): real textured head, hair, exposed arms/legs, and shoes, eliminating any "bald mannequin" regression in the final composed human.

### 3.3 Exact Watertight SMPL-X Body-SDF Cloth Draping & Studio UV Evaluation
Instead of computing an open-surface cloth SDF and tucking inner-body vertices inward (which can gouge the isolated body mesh), V2 keeps `inner_body_opt.obj` **100% anatomically un-dented (`0.00 cm` displacement)** and drapes only the garment outward against the closed manifold SMPL-X body (`WatertightBodySDF` in `src/stage2c_disentangle.py`):
1. **Exact Baerentzen–Aanaes Pseudonormal Body-SDF:** For every garment vertex $\mathbf{g}_j$, we compute exact vectorized point-to-triangle distance to the $k=12$ nearest SMPL-X triangles and determine exact inside/outside sign via the Baerentzen–Aanaes angle-weighted pseudonormal $\mathbf{n}_{\text{pseudo}}(\mathbf{q}_j^*)$ (face normal on interior, adjacent-face average on edges, angle-weighted vertex normal on vertices):
   $$\text{SDF}_{\text{body}}(\mathbf{g}_j) = \operatorname{sign}\!\Big(\big\langle \mathbf{g}_j - \mathbf{q}_j^*,\, \mathbf{n}_{\text{pseudo}}(\mathbf{q}_j^*) \big\rangle\Big)\,\big\|\mathbf{g}_j - \mathbf{q}_j^*\big\|_2$$
   where $\text{SDF}_{\text{body}}(\mathbf{g}_j) < 0$ iff $\mathbf{g}_j$ penetrates inside the closed SMPL-X body, defining exact watertight penetration rate $\text{Pen}(\%) = \frac{100}{N_g}\sum_{j=1}^{N_g} \mathbb{I}[\text{SDF}_{\text{body}}(\mathbf{g}_j) < 0]$.
2. **Smooth Outward Cloth Draping Objective:** With normalized outward clearance margin $\tau = (6.0 / 1700.0)\,H_b$, we optimize garment offsets $\Delta \mathbf{G}$ (with $\Delta \mathbf{V} \equiv \mathbf{0}$):
   $$\mathcal{L}(\Delta \mathbf{G}) = \sum_{j=1}^{N_g} \max\!\big(0,\, \tau - \text{SDF}_{\text{body}}(\mathbf{g}_j + \Delta \mathbf{g}_j)\big)^2 + \lambda_{\text{lap}} \|L_g \Delta \mathbf{G}\|_F^2 + \lambda_{\text{edge}} \sum_{(a,b)\in \mathcal{E}_g} \big(\|\mathbf{g}'_b - \mathbf{g}'_a\|_2 - l_{ab}^0\big)^2$$
   followed by a residual clearance pass until $\text{Pen} = 0.0\%$ (strictly $< 0.5\%$), updating `garment_layer.glb` vertices in-place to preserve UV coordinates.
3. **Studio-Shaded Pure-NumPy UV Evaluation (`src/evaluate.py`):** Stage 3 renders all layers via a pure-NumPy per-pixel float32 Z-buffer UV rasterizer upgraded with **2x Supersampled Anti-Aliasing (SSAA)** (`PIL.Image.Resampling.LANCZOS`) and **soft directional studio lighting** ($\text{shade} = 0.72 + 0.22\,I_{\text{key}} + 0.06\,I_{\text{fill}}$). Row 3 composes `non_garment_layer.glb` + draped `garment_layer.glb` + un-dented `inner_body_opt.obj` and evaluates Silhouette IoU, 9-keypoint normalized 2D Landmark Error, exact watertight Cloth Penetration Rate (%), and Multi-View Identity Similarity (Eq. 1) across yaw angles $\pi \in \{-30^\circ, -15^\circ, +15^\circ, +30^\circ\}$:
   $$\mathcal{L}_{\text{id}} = 1 - \cos\!\Big(\phi(I_{\text{crop}}),\; \phi\big(\mathcal{R}(\hat{M}_{\text{face}}, \hat{T}, \pi)\big)\Big), \qquad \text{Identity Sim} = 1 - \mathcal{L}_{\text{id}}$$

---

## 4. Quantitative Benchmarking, Ablations & Failure Analysis (Rubric: 25%)

### 4.1 Aggregate 3-Row Ablation Table ($N = 11$ Subjects, V2)

| Method Variant | Silhouette IoU $\uparrow$ | 2D Landmark Err $\downarrow$ | Identity Sim $\uparrow$ | Penetration Rate $\downarrow$ | Peak VRAM (GB) | Runtime (min/subj) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | $0.5569 \pm 0.0771$ | $0.1166 \pm 0.0607$ | $0.5729 \pm 0.1259$ | N/A (single mesh) | 14.16 | $1.99 \pm 0.02$ |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | $0.7033 \pm 0.1663$ | $0.0798 \pm 0.0707$ | $0.6415 \pm 0.1473$ | $22.15 \pm 10.59\%$ | 12.45 | $4.23 \pm 0.41$ |
| **3. Full Track B (Disentangled + SDF Fix)** | **$0.6989 \pm 0.1622$** | **$0.0813 \pm 0.0720$** | **$0.6377 \pm 0.1534$** | **$0.01 \pm 0.02\%$** | **12.45** | **$5.36 \pm 0.66$** |

*Overall V2 end-to-end mean runtime (Baseline + Full Track B + Evaluation): **7.34 min/subject** ($< 20.0$ min budget); overall peak VRAM: **14.16 GB** ($\le 15.0$ GB T4 cap); **9/11 subjects at `0.00%` penetration** (max `0.08%`, `< 1.0%` target); `0.00 cm` inner-body distortion. On the standalone `subject1.jpg` reference run (`report/ablation_renders.png`), Full Track B achieves IoU **$0.8296$** (vs. LHM $0.6365$), Landmark Error **$0.0376$** (vs. $0.0644$), Identity Similarity **$0.7600$** (vs. $0.5810$), and **`0.00%`** penetration (down from $13.07\%$) in $8.69\text{ min}$ at $14.15\text{ GB}$ peak VRAM.*

### 4.2 Per-Subject Breakdown ($N = 11$, V2)

| Subject | LHM IoU $\uparrow$ | Track B IoU $\uparrow$ | Track B LM Err $\downarrow$ | Track B ID Sim $\uparrow$ | Pen Before $\to$ After $\downarrow$ | Peak VRAM (GB) | Total Min |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **subject1** *(Hero)* | 0.6368 | **0.8421** | 0.0354 | 0.7502 | 18.43% $\to$ **0.04%** | 14.16 | 7.15 |
| subject2 | 0.6155 | 0.7382 | 0.0463 | 0.4968 | 9.16% $\to$ **0.00%** | 14.16 | 7.20 |
| subject3 *(Challenging)* | 0.4367 | 0.4288 | 0.2373 | 0.5543 | 5.66% $\to$ **0.00%** | 14.16 | 7.07 |
| subject4 *(Challenging)* | 0.3871 | 0.4300 | 0.1989 | 0.2989 | 23.73% $\to$ **0.00%** | 14.15 | 7.90 |
| subject5 | 0.5295 | 0.5864 | 0.1054 | 0.5291 | 13.27% $\to$ **0.00%** | 14.16 | 7.08 |
| subject6 *(Challenging)* | 0.5417 | 0.6014 | 0.1111 | 0.5734 | 12.30% $\to$ **0.00%** | 14.16 | 9.33 |
| **subject7** *(Hero)* | 0.5516 | **0.8065** | 0.0288 | 0.6800 | 37.19% $\to$ **0.08%** | 14.16 | 6.94 |
| subject8 | 0.5932 | 0.6535 | 0.0684 | 0.7919 | 28.59% $\to$ **0.00%** | 14.16 | 6.97 |
| **subject9** *(Hero)* | 0.6390 | **0.8668** | 0.0327 | **0.8148** | 34.91% $\to$ **0.00%** | 14.16 | 7.02 |
| **subject10** *(Hero)* | 0.5965 | **0.8960** | **0.0116** | 0.7466 | 25.64% $\to$ **0.00%** | 14.16 | 7.11 |
| **subject11** *(Hero)* | 0.5978 | **0.8381** | 0.0182 | 0.7790 | 34.77% $\to$ **0.00%** | 14.16 | 7.00 |

### 4.3 V1 vs. V2 Pipeline Architecture Ablation ($N = 11$)
To isolate the quantitative impact of our V2 upgrades (higher-res TRELLIS `simplify=0.70`, `smpler_x_b32`, 6-view white-bg `sam2.1_hiera_base_plus` + MRF partitioning, watertight SMPL-X Body-SDF draping, and full textured composition), Table 4.3 directly contrasts V1 and V2 across the identical 11-subject suite:

| Pipeline Version (Track B Row 3) | Silhouette IoU $\uparrow$ | Identity Sim $\uparrow$ | Penetration Rate $\downarrow$ | Body Distortion $\downarrow$ | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **V1 Baseline Track B** *(single-view SAM 2 tiny, open-cloth SDF + body tuck)* | $0.6605 \pm 0.1252$ | $0.6047 \pm 0.1075$ | $0.31 \pm 0.06\%$ | Up to $15.29\text{ cm}$ tuck | 14.16 |
| **V2 Final Track B** *(6-view SAM 2 B+, watertight Body-SDF, full textured compose)* | **$0.6989 \pm 0.1622$** | **$0.6377 \pm 0.1534$** | **$0.01 \pm 0.02\%$** | **$0.00\text{ cm}$ (un-dented)** | **14.16** |

### 4.4 Quantitative Findings & Hero Visual Results
* **Decisive Gains Over LHM-MINI:** Full Track B beats LHM-MINI on **10/11** individual subjects in Silhouette IoU (**$0.6989$ vs. $0.5569$**, $+0.1420$ mean gain), cuts 2D Landmark Error by **30.3%** (**$0.0813$ vs. $0.1166$**, down to `0.0116` on `subject10` and `0.0182` on `subject11`), and lifts Multi-View Identity Similarity from **$0.5729$ to $0.6377$** (peaking at `0.8148` on `subject9`).
* **Zero-Cost Penetration Elimination (Row 2 vs. Row 3):** Without draping, TRELLIS + SMPLer-X exhibits **$22.15\% \pm 10.59\%$** watertight penetration (up to `37.19%` on `subject7`). Our watertight Body-SDF draping eliminates **99.95%** of penetration down to **$0.01\% \pm 0.02\%$** (**9/11 at `0.00%`**) while preserving Row 2's geometry and identity almost losslessly (IoU `0.7033` $\to$ `0.6989`, ID Sim `0.6415` $\to$ `0.6377`) with `0.00 cm` body denting.

![Hero 6-Panel Ablation Gallery (V2) across subject1, subject7, subject9, subject10, and subject11](hero_ablation_grid.png)

**Hero Subject Highlights (Figure above):**
* **`subject1` (loose denim skirt + striped shirt):** Clean non-body-hugging garment separation, crisp 2048px UV textures, coherent 180° back-view texture completion, and near-zero penetration (`IoU 0.8421`, `ID Sim 0.7502`, `Pen 18.43% -> 0.04%`).
* **`subject7` (crop top + jeans):** Resolves the highest raw penetration in the dataset (`37.19% -> 0.08%`) with zero body gouging and strong silhouette alignment (`IoU 0.8065`, `LM Err 0.0288`).
* **`subject9` (crossed arms + shirt/trousers):** Highest Identity Similarity (**`0.8148`**) and `0.8668` IoU at `0.00%` penetration despite self-occluding crossed arms.
* **`subject10` & `subject11`:** Highest Track B Silhouette IoU (**`0.8960`**) and lowest 2D Landmark Error (**`0.0116`** on `subject10`, `0.0182` on `subject11`), both achieving **`0.00%`** penetration with studio-clean composed renders.

### 4.5 Failure Modes & Limitations
Explicitly diagnosing challenging in-the-wild cases clarifies remaining boundaries of monocular garment disentanglement:

![Challenging and Failure Mode Analysis (V2) on subject3, subject4, and subject6](failure_cases_grid.png)

1. **`subject3` (Extreme Mid-Air Jumping Pose):** Even with `0.00%` watertight penetration, the highly articulated airborne jump creates large 2D pose/camera discrepancies between SMPLer-X, TRELLIS, and orthographic evaluation (`Track B IoU 0.4288` vs. `LHM 0.4367`, `LM Err 0.2373`).
2. **`subject4` (Cluttered Outdoor Jungle Background & Profile Pose):** V2's 6-view white-background SAM 2 completely rescued garment extraction from dense jungle foliage—allowing Full Track B to **beat LHM IoU (`0.4300` vs. `0.3871`)** at `0.00%` penetration. However, the subject's side-profile orientation and dense foliage in the raw input photo still degrade GrabCut foreground evaluation and face-crop Identity Similarity (`0.2989`).
3. **`subject6` (Windswept Flowing Dress in Side Profile):** Loose, wind-blown fabric extends far outside the SMPL-X silhouette in side profile (`IoU 0.6014`, `LM Err 0.1111`, `Pen 0.00%`).
4. **Interior Mask Holes on Isolated Garments (Future Work):** Multi-view SAM 2 occasionally leaves small interior holes on high-contrast patterned garments in Panel 5's isolated cloth view; applying 3D mesh-graph topological hole filling on `trellis_aligned.glb` (prototyped in `src/demo_garment_swap.py`) cleanly closes enclosed holes and enables downstream 3D virtual try-on.

---

## 5. Reproducibility, Code Architecture & Artifacts (Rubric: 20%)

The repository is structured for one-click Colab Free Tier T4 reproducibility with strict environment isolation and automated failure diagnostics (`=== DIAGNOSTIC BLOCK ===`):
* **Configuration & Core Utilities:** `configs/default.yaml` (single source of truth for V2 checkpoints `smpler_x_b32`, `sam2.1_hiera_base_plus.pt`, `simplify=0.70`, `texture_size=2048`, and `< 1.0%` penetration threshold); `src/utils_io.py` (`StageProfiler`, `update_results_markdown`, `run_with_diagnostics`, `run_streamed`, `load_rgb_image_safe`, `free_colab_disk_cache`).
* **Modular Pipeline Stages:** `src/stage1_baseline_lhm.py`, `src/stage2a_trellis.py`, `src/stage2b_smplerx.py`, `src/stage2c_disentangle.py`, `src/evaluate.py`, resume-safe `src/batch_evaluate.py`, CPU figure builder `src/build_report_figures.py`, and standalone virtual try-on post-processing module `src/demo_garment_swap.py`.
* **Interactive Driver & Living State:** `run_pipeline.ipynb` (modular Cells `0.1`–`4.1` with automatic `sys.modules` reload, `PIP_NO_CACHE_DIR=1`, and disk-cache cleanup) and `CONTEXT.md` (living architecture and line-number index kept strictly under 2,500 words).
* **Synced V2 Report Artifacts:** `report/results_summary.md`, `report/eval_metrics.json`, `report/batch_results_summary.md`, `report/batch_summary.json`, `report/ablation_renders.png`, `report/hero_ablation_grid.png`, `report/failure_cases_grid.png`, `report/batch_ablation_grid.png`, and `report/final_report.md`.

---

## Appendix A: Full 11-Subject Qualitative Ablation Grid (V2)

For complete transparency across the entire $N = 11$ evaluation suite (`subject1.jpg`–`subject11.jpg`), Figure A.1 presents all 11 V2 rows side-by-side—showing **(1) Input RGB**, **(2) Clean White-Bg SAM 2 B+ Garment Mask**, **(3) Baseline LHM-MINI (Posed & RGB)**, **(4) TRELLIS + SMPLer-X B32 Before SDF Fix**, **(5) 3A Disentangled Layers (Un-dented `Body | Cloth 0° | Cloth 180°`)**, and **(6) 3B Full Track B Composed (2x SSAA Studio-Shaded, `0.01%` Mean Penetration)**.

![Full 11-Subject 6-Panel Ablation Grid (V2, subject1 through subject11)](batch_ablation_grid.png)
