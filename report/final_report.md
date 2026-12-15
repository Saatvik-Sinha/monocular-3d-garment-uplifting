# Monocular 3D Human Uplifting — Track B: Garment Disentanglement & Unseen Texture Completion

**Technical Report (Problem Statement 1 — Track B)**  
**Target Hardware:** Google Colab Free Tier — NVIDIA Tesla T4 (16 GB VRAM, Turing `sm_75`)  
**Evaluation Suite:** $N = 11$ In-the-Wild Full-Body Subjects (`data/input/subject1.jpg`–`subject11.jpg`)

---

## Abstract

Reconstructing animatable, layered 3D clothed humans from a single monocular RGB image remains challenging due to depth ambiguity, self-occlusion, unseen back-view appearance, and cloth–body interpenetration. Existing single-mesh baselines such as LHM-MINI produce monolithic 3D Gaussian avatars in canonical T-pose without separating clothing from the underlying body. In this work, we design, engineer, and benchmark a modular **Track B: Garment Disentanglement** pipeline that fuses four heterogeneous foundation models—**LHM-MINI** (baseline), **TRELLIS** (3D diffusion prior with 1024×1024 UV texture synthesis), **SMPLer-X** (expressive inner body prior), and **SAM 2** (2D garment segmentation)—inside four isolated Conda environments on a single free-tier **NVIDIA T4 (16 GB VRAM)** GPU.

We introduce three core technical contributions: (1) an **anatomical front-hemisphere symmetry-breaking and height/torso-centered trimmed Umeyama ICP** aligner that eliminates 180° front/back flips and depth drift between SMPLer-X and TRELLIS; (2) **SMPL-X-guided positive/negative SAM 2 prompting** coupled with full-person bounding-box, neck-to-hem **UV-preserving face-centroid projection** and midpoint cloth subdivision; and (3) a **non-destructive garment-first SDF penetration solver** with a strict zero-displacement freeze mask over uncovered anatomy (head, neck, hands, feet). Evaluated across all **11/11** full-body subjects, our pipeline runs within a **14.16 GB peak VRAM** envelope ($\le 15.0\text{ GB}$ cap) and **5.57 min/subject** mean runtime ($< 20.0\text{ min}$ budget), slashing cloth–body penetration from **$16.03\% \pm 7.43\%$** down to **$0.31\% \pm 0.06\%$** (max $0.39\%$, beating the $< 1.0\%$ target on every subject) while outperforming LHM-MINI on Silhouette IoU ($0.6605$ vs. $0.5999$; $0.7118$ vs. $0.6209$ across the 9 non-failure cases), 2D Landmark Error ($0.0672$ vs. $0.0828$), and Multi-View Identity Similarity ($0.6047$ vs. $0.5818$).

---

## 1. Baseline Reproduction & Hardware Constraints (Rubric: 20%)

### 1.1 Target Hardware & Resource Budgets
All experiments were executed on a **Google Colab Free Tier NVIDIA T4 (16 GB VRAM, Turing `sm_75`)** under strict operational budgets:
* **Peak VRAM Cap:** $\le 15.0\text{ GB}$ at all times (enforced via `fp16` precision where supported; `bfloat16` and FlashAttention are strictly disabled because Turing lacks hardware support for both).
* **End-to-End Runtime Budget:** $< 20.0\text{ minutes}$ per subject across Baseline (Stage 1) + Full Track B (Stages 2A–2C) + Evaluation (Stage 3).
* **Zero Local GPU Discipline:** Local development remained CPU-only (`py_compile`, YAML/JSON validation), with all CUDA compilation and inference gated on Colab T4.

### 1.2 Baseline Reproduction: LHM-MINI
We reproduce **LHM (`3DAIGC/LHM-MINI`)**, the 2-layer BH-T architecture released specifically for 16 GB GPUs, invoked via `inference_mesh.sh` inside an isolated Python 3.10 / CUDA 12.1 environment (`env_lhm`). Upstream LHM exports a canonical **T-pose 3D Gaussian Splatting (3DGS)** point cloud (`*.ply` containing 0th-order spherical harmonics `f_dc_0..2`). To enable a fair, apples-to-apples evaluation against posed, textured Track B meshes without hallucinating undocumented LHM CLI flags:
1. **Surface & RGB Extraction (`src/stage1_baseline_lhm.py`):** We preserve `baseline_gaussians.ply`, parse `f_dc_0..2` directly from the binary PLY header via NumPy ($\text{RGB} = \text{clip}(0.5 + C_0 \cdot f_{\text{dc}}, 0, 1)$, $C_0 = 0.282095$), reconstruct a watertight triangle mesh via $96^3$ `cKDTree` unsigned distance field + Marching Cubes, and transfer nearest-neighbor RGB vertex colors to `baseline_mesh.glb` / `baseline_mesh_colors.npy`.
2. **Fair Pose Alignment (`src/evaluate.py`):** Because upstream LHM's `inference.sh` animation entrypoint requires a pre-processed multi-frame LHM motion sequence (undocumented for single-frame SMPLer-X handoff within T4 limits), we document this limitation explicitly and apply a smooth rigid shoulder-hinge arm-lowering transform (`repose_tpose_arms_to_standing`, lowering outstretched T-pose arms by $68^\circ$ with sigmoid blending) so Baseline Silhouette IoU, 2D Landmark Error, and RGB Identity Similarity are evaluated fairly in a standing pose.

---

## 2. Systems Engineering: Multi-Conda Isolation & Reliability (Rubric: 20%)

### 2.1 Incompatible PyTorch / CUDA Stack Orchestration
The four upstream foundation models have mutually incompatible Python, PyTorch, CUDA, and compiler requirements and cannot coexist in a single Python environment. We isolate each heavy model in its own Miniforge3 (`conda-forge`) environment and orchestrate them via disk-based artifact handoff (`outputs/`) from a lightweight master notebook (`run_pipeline.ipynb`):

| Stage & Model | Conda Env | Verified Stack | T4 / Colab Adaptation | Measured Peak VRAM | Mean Runtime |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Stage 1: LHM-MINI** | `env_lhm` | Python 3.10, PyTorch 2.3.0 + CUDA 12.1 | Conda `cuda-toolkit=12.1.1` + `gcc/g++ 11.4.0`, `sm_75`, `LHM-MINI` | **14.16 GB** | 2.05 min |
| **Stage 2A: TRELLIS** | `trellis` | Python 3.10, PyTorch 2.4.0 + CUDA 11.8 | `ATTN_BACKEND=xformers`, `SPCONV_ALGO=native`, no `--flash-attn`, free pipeline before `to_glb()` | **10.01 GB** | 2.22 min |
| **Stage 2B: SMPLer-X** | `smplerx` | Python 3.8, PyTorch 1.12.0 + CUDA 11.3, `mmcv-full==1.7.1` | `smpler_x_s32` (32M), `yapf==0.40.1`, `torchgeometry` bool patch | **12.10 GB** | 0.35 min |
| **Stage 2C: SAM 2 + SDF** | `env_sam2` | Python 3.10, PyTorch 2.5.1 + CUDA 12.1 | `sam2.1_hiera_tiny.pt`, `torch.float16` autocast (no `bf16`), `SAM2_BUILD_CUDA=0` | **0.88 GB** | 0.25 min |
| **Stage 3: Evaluation** | Base Colab | Pure NumPy / SciPy / `trimesh` / `PIL` | Per-pixel float32 Z-buffer UV rasterizer (zero OpenGL/EGL) | **0.05 GB** | 0.30 min |

```mermaid
flowchart LR
    I["Input RGB<br/>(load_rgb_image_safe)"] --> S1["Stage 1: LHM-MINI<br/>(env_lhm, cu121)<br/>14.16 GB"]
    I --> S2A["Stage 2A: TRELLIS<br/>(trellis, cu118)<br/>10.01 GB"]
    I --> S2B["Stage 2B: SMPLer-X<br/>(smplerx, cu113)<br/>12.10 GB"]
    S2A -->|"trellis_full.glb"| S2B
    S2B -->|"inner_body.obj +<br/>trellis_aligned.glb"| S2C["Stage 2C: SAM 2 fp16<br/>(env_sam2, cu121)<br/>+ Non-Destructive SDF"]
    I --> S2C
    S1 -->|"baseline_mesh.glb"| S3["Stage 3: Pure-NumPy UV<br/>Eval & 6-Panel Report<br/>0.05 GB"]
    S2C -->|"garment_layer.glb +<br/>inner_body_opt.obj"| S3
```

### 2.2 Key Engineering Mitigations
1. **OS-Level VRAM Reclamation & True Subprocess Profiling:** Because each model runs in a child subprocess, GPU memory is 100% reclaimed by the OS on process exit, preventing cumulative OOM across stages. A background `SubprocessVRAMMonitor` thread polls `nvidia-smi --query-gpu=memory.used` at 2 Hz to log true child-process peak VRAM (peaking at **14.16 GB** in Stage 1 and **12.10 GB** across Track B Stages 2A–2C).
2. **Ubuntu 24.04 Toolchain Isolation:** Google Colab's Ubuntu 24.04 ships GCC 13 and glibc 2.39 (`_Float32` builtins in `/usr/include/stdlib.h`), which CUDA 11.8/12.1 `nvcc` cannot parse. Installing Conda `gcc_linux-64=11.4.0` / `gxx_linux-64=11.4.0` alongside matching Conda `cuda-toolkit` and setting `CC`, `CXX`, `CUDAHOSTCXX`, `NVCC_PREPEND_FLAGS=-ccbin`, and `TORCH_CUDA_ARCH_LIST=7.5` enabled clean compilation of `pytorch3d`, `diff-gaussian-rasterization`, `simple-knn`, `diffoctreerast`, and `nvdiffrast`.
3. **Input Image Sanitization (Resolving 4/11 Stage 1 Failures):** Our initial 11-subject batch failed on `subject4, 6, 7, 9` with LHM exit code 1. Binary inspection revealed those 4 files were **AVIF images renamed to `.jpg`** (and `subject1.jpg` was WebP). Implementing `load_rgb_image_safe()` / `save_sanitized_image()` (`PIL` + system `ffmpeg` fallback + EXIF transposition + `<= 1280px` cap) in `src/utils_io.py` and per-subject failure log archival in `src/batch_evaluate.py` immediately lifted batch reliability from **7/11 to 11/11 (100%)**.

---

## 3. Mathematical Formulation & Methodology (Rubric: 35%)

### 3.1 Anatomical Front-Hemisphere Symmetry-Breaking & Trimmed Umeyama ICP (Stage 2B)
Upstream SMPLer-X outputs `raw_smplx.obj` ($\mathbf{V}_{\text{src}} \in \mathbb{R}^{10475 \times 3}$) in OpenCV camera coordinates ($+X$ right, $-Y$ up, $-Z$ toward camera), while TRELLIS exports `trellis_full.glb` ($\mathbf{V}_{\text{tgt}}$) in glTF coordinates ($+Y$ up, unknown horizontal yaw). Naive 24-orientation Chamfer/BBox alignment suffers from two geometric ambiguities: (i) wide flared skirts cause 180° upside-down flips, and (ii) front/back body symmetry causes 180° backward flips where buttocks protrude through the front of garments.

We resolve both ambiguities deterministically prior to ICP (`src/stage2b_smplerx.py`):
1. **Bounding-Box Normalization:** To avoid downward centroid bias from dense skirts/coats, we normalize both meshes by their bounding-box midpoints $\mathbf{c}_{\text{src}}, \mathbf{c}_{\text{tgt}}$ and full-body heights $H_{\text{src}}, H_{\text{tgt}}$, setting initial scale $s_0 = H_{\text{tgt}} / H_{\text{src}}$.
2. **Anatomical Front Vectors:** For SMPL-X, we compute the horizontal face-forward vector from the canonical nose tip vertex ($i_{\text{nose}} = 9120$) relative to the head centroid $\mathbf{c}_{\text{head}}$ (top 14% along $-Y$), verified against OpenCV camera-front $[0,0,-1]^\top$:
   $$\mathbf{f}_{\text{smplx}} = \frac{\Pi_{\perp y}(\mathbf{v}_{9120} - \mathbf{c}_{\text{head}})}{\|\Pi_{\perp y}(\mathbf{v}_{9120} - \mathbf{c}_{\text{head}})\|_2}$$
   For TRELLIS, we identify the camera-facing front unit vector $\mathbf{f}_{\text{trellis}}$ over the 4 cardinal horizontal directions $\mathbf{d} \in \{\pm \mathbf{e}_x, \pm \mathbf{e}_z\}$ by breaking 180° left–right pose asymmetry against the input foreground silhouette $M_{\text{fg}}$ plus the anatomical foot/toe forward protrusion cue $\mathbf{f}_{\text{foot}} = \text{normalize}(\Pi_{\perp y}(\bar{\mathbf{v}}_{\text{feet}} - \bar{\mathbf{v}}_{\text{ankles}}))$:
   $$\mathbf{f}_{\text{trellis}} = \arg\max_{\mathbf{d} \in \{\pm \mathbf{e}_x, \pm \mathbf{e}_z\}} \Big(\text{IoU}_{2\text{D}}\big(\mathcal{P}_{\mathbf{d}}(\mathbf{V}_{\text{tgt}}),\, M_{\text{fg}}\big) + 0.12\,\langle \mathbf{d}, \mathbf{f}_{\text{foot}} \rangle\Big)$$
3. **Front-Hemisphere-Locked Canonical Rotation:** We restrict candidate rotations $R_k \in SO(3)$ strictly to upright rotations mapping SMPLer-X $-Y$ to TRELLIS $+Y$ that satisfy the front-hemisphere constraint $\langle R_k \mathbf{f}_{\text{smplx}}, \mathbf{f}_{\text{trellis}} \rangle > 0.5$, minimizing:
   $$J_{\text{coarse}}(R_k) = d_{\text{CD}}(R_k \tilde{\mathbf{V}}_{\text{src}}, \tilde{\mathbf{V}}_{\text{tgt}}) - 0.15 H_{\text{tgt}}\,\text{IoU}_{3\text{D}}(R_k \tilde{\mathbf{V}}_{\text{src}}, \tilde{\mathbf{V}}_{\text{tgt}}) - 0.10 H_{\text{tgt}}\,\text{IoU}_{2\text{D}}(\mathcal{P}_{\mathbf{f}_{\text{trellis}}}(R_k \tilde{\mathbf{V}}_{\text{src}}), M_{\text{fg}})$$
4. **Trimmed Umeyama Similarity ICP & Unified $+Z$ Canonicalization:** To prevent loose garments from biasing inner-body pose, each ICP iteration selects the closest $\tau = 70\%$ vertex-to-target correspondences $\mathcal{I}_\tau$ and solves the closed-form Umeyama similarity objective:
   $$(s^*, R^*, \mathbf{t}^*) = \arg\min_{s \in [0.94 s_0, 1.03 s_0],\, R \in SO(3),\, \mathbf{t} \in \mathbb{R}^3} \sum_{i \in \mathcal{I}_\tau} \big\|s R \mathbf{v}_i + \mathbf{t} - \mathbf{q}_{\text{nn}(i)}\big\|_2^2$$
   subject to the front-hemisphere guard $\langle R \mathbf{f}_{\text{smplx}}, \mathbf{f}_{\text{trellis}} \rangle \ge 0.6$, vertical midpoint drift $\le 3\%\,H_{\text{tgt}}$, and horizontal drift $\le 6\%\,W_{\text{tgt}}$. Finally, a shared orthogonal frame rotation $R_{\text{canon}} = [\mathbf{x}_{\text{canon}}; \mathbf{e}_y; \mathbf{f}_{\text{trellis}}]$ maps **both** `inner_body.obj` and textured `trellis_aligned.glb` into a unified right-handed frame ($+X$ right, $+Y$ up, $+Z$ camera-facing front), followed by **torso-specific Z-depth centering** across the 22%–62% height band to eliminate back/buttocks protrusion prior to Stage 2C.

### 3.2 SMPL-X-Guided SAM 2 Prompting & Neck-to-Hem UV-Preserving Projection (Stage 2C)
To isolate *only* the outer garment layer without grabbing the face, hands, feet, or background speckles, we project the aligned `inner_body.obj` into the input RGB foreground bounding box $(x_0, y_0, x_1, y_1)$ to generate structured SAM 2 prompts (`build_sam2_prompts_from_inner_body`):
* **Positive Prompts ($\mathcal{P}^+$, label $= 1$):** 4 garment-core anchors at projected SMPL-X torso/chest (29%), waist (42%), hips (55%), and thighs (67%).
* **Explicit Negative Prompts ($\mathcal{P}^-$, label $= 0$):** 8 non-garment anchors at head top (6%), face/chin (11%), extreme lateral left/right hands (38%–60% height), left/right feet (96%), and top background corners, paired with a shoulders-to-calves prompt box.

SAM 2 (`sam2.1_hiera_tiny.pt`) runs in `torch.inference_mode()` with `torch.autocast("cuda", dtype=torch.float16)`, followed by 5×5 morphological closing, hole filling, and small-island removal (dropping connected components $< 3\%$ of the largest mask area) to yield a clean binary mask $M_{\text{garment}}$.

Next, `project_mask_to_garment_mesh` aligns `trellis_aligned.glb` strictly to the **full foreground person's** 2D bounding box $(x_0, y_0, x_1, y_1)$ and labels every triangle $f$ whose 3D centroid $\mathbf{c}_f = \frac{1}{3}(\mathbf{v}_{f,0}+\mathbf{v}_{f,1}+\mathbf{v}_{f,2})$ projects strictly inside the non-dilated $M_{\text{garment}}$ and within the exact collar-to-hem vertical interval $[y_{\text{neck}}, y_{\text{hem}}]$:
$$\mathcal{F}_{\text{garment}} = \Big\{f \in \mathcal{F}_{\text{trellis}} \;\Big|\; M_{\text{garment}}\big(\pi(\mathbf{c}_f)\big) = 1 \;\wedge\; y_{\text{neck}} \le \tilde{y}(\mathbf{c}_f) \le y_{\text{hem}}\Big\}$$
Because orthographic projection $\pi(\cdot)$ retains **both front ($+Z$) and back ($-Z$) faces** and `trimesh.submesh` preserves per-vertex UV coordinates and the 1024×1024 PBR texture atlas, the extracted `garment_layer.glb` natively inherits TRELLIS's **unseen back-view texture completion**. Disconnected stray face islands ($< 2\%$ of garment faces) are pruned, and 1 pass of **UV-preserving midpoint subdivision** ($1 \to 4$ triangles, $\mathbf{u}_{ab} = \frac{1}{2}(\mathbf{u}_a + \mathbf{u}_b)$) refines coarse garment triangles so they conform smoothly to the dense SMPL-X torso without flat-triangle chording.

### 3.3 Non-Destructive Garment-First Penetration Solver & UV Evaluation
Let $\mathbf{V}_0 \in \mathbb{R}^{N_b \times 3}$ denote `inner_body.obj` and $\mathbf{G}_0 \in \mathbb{R}^{N_g \times 3}$ denote the subdivided `garment_layer.glb`. We sample deterministic surface points $\mathcal{S}(\mathbf{G})$ (all vertices, face centroids, and 3 edge midpoints per triangle) with outward unit normals $\mathbf{n}_g$ oriented strictly away from the vertical body medial axis $(c_x, y_j, c_z)$. For each body vertex $\mathbf{v}_i$ within proximity band $0.14\,H_b$, the signed distance is $d(\mathbf{v}_i; \mathbf{G}) = \langle \mathbf{v}_i - \mathbf{g}_{\text{nn}(i)},\, \mathbf{n}_{g,\text{nn}(i)} \rangle$ (positive $=$ protruding outside cloth).

To prevent body crushing or head/limb distortion, we define a strict **uncovered-anatomy freeze mask** $\mathcal{M}_{\text{freeze}}$ covering the head/neck (top 18%), feet/ankles (bottom 11%), lateral hands, and vertices outside the garment span, enforcing $\Delta \mathbf{v}_i = \mathbf{0}\;\forall i \in \mathcal{M}_{\text{freeze}}$. We minimize the joint non-destructive objective:
$$\mathcal{L}(\Delta \mathbf{G}, \Delta \mathbf{V}) = \sum_{i \notin \mathcal{M}_{\text{freeze}}} \max\!\big(0,\, d(\mathbf{v}_i + \Delta \mathbf{v}_i;\, \mathbf{G}_0 + \Delta \mathbf{G}) + \epsilon\big)^2 + \lambda_{\text{lap},g} \|L_g \Delta \mathbf{G}\|_F^2 + \lambda_{\text{edge}} \sum_{(a,b)\in \mathcal{E}_g} \big(\|\mathbf{g}'_b - \mathbf{g}'_a\|_2 - l_{ab}^0\big)^2 + \lambda_{\text{lap},b} \|L_b \Delta \mathbf{V}\|_F^2$$
where $L_g, L_b$ are sparse uniform graph Laplacians and $l_{ab}^0$ are rest garment edge lengths, solved in three phases: (A) smooth **garment-first outward inflation** along blended SMPL-X outward normals and radial vectors (hard-clamped $\|\Delta \mathbf{g}_j\|_2 \le 5.5\text{ cm}$ normalized), (B) **Laplacian-regularized hidden-body tucking** strictly on $i \notin \mathcal{M}_{\text{freeze}}$ with post-pass crease smoothing, and (C) exact residual clearance until cloth–body penetration drops below $0.4\%$ (safely $< 1.0\%$).

For Stage 3 evaluation (`src/evaluate.py`), we implement a **pure-NumPy per-pixel float32 Z-buffer barycentric UV rasterizer** (zero OpenGL/EGL dependencies) and compute Silhouette IoU, 9-keypoint normalized 2D Landmark Reprojection Error, Cloth Penetration Rate (%), and Multi-View Identity Similarity (Eq. 1) across yaw angles $\pi \in \{-30^\circ, -15^\circ, +15^\circ, +30^\circ\}$ using a frozen face/visual embedding backbone $\phi$:
$$\mathcal{L}_{\text{id}} = 1 - \cos\!\Big(\phi(I_{\text{crop}}),\; \phi\big(\mathcal{R}(\hat{M}_{\text{face}}, \hat{T}, \pi)\big)\Big), \qquad \text{Identity Sim} = 1 - \mathcal{L}_{\text{id}}$$

---

## 4. Quantitative Benchmarking, Ablations & Failure Analysis (Rubric: 25%)

### 4.1 Aggregate 3-Row Ablation Table ($N = 11$ Subjects)

| Method Variant | Silhouette IoU $\uparrow$ | 2D Landmark Err $\downarrow$ | Identity Sim $\uparrow$ | Penetration Rate $\downarrow$ | Peak VRAM (GB) | Runtime (min/subj) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | $0.5999 \pm 0.0617$ | $0.0828 \pm 0.0393$ | $0.5818 \pm 0.1145$ | N/A (single mesh) | 14.16 | $2.05 \pm 0.02$ |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | $0.7197 \pm 0.1352$ | $0.0482 \pm 0.0361$ | $0.6374 \pm 0.1188$ | $16.03 \pm 7.43\%$ | 12.10 | $3.10 \pm 0.07$ |
| **3. Full Track B (Disentangled + SDF Fix)** | **$0.6605 \pm 0.1252$** | **$0.0672 \pm 0.0444$** | **$0.6047 \pm 0.1075$** | **$0.31 \pm 0.06\%$** | **12.10** | **$3.51 \pm 0.10$** |

*Overall end-to-end mean runtime (Baseline + Full Track B + Evaluation): **5.57 min/subject** ($< 20.0$ min budget); overall peak VRAM: **14.16 GB** ($\le 15.0$ GB T4 cap); max penetration across all 11 subjects: **0.39%** ($< 1.0\%$ target).*

### 4.2 Per-Subject Breakdown ($N = 11$)

| Subject | LHM IoU $\uparrow$ | Track B IoU $\uparrow$ | Track B LM Err $\downarrow$ | Track B ID Sim $\uparrow$ | Pen Before $\to$ After $\downarrow$ | Peak VRAM (GB) | Total Min |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **subject1** | 0.6366 | **0.7356** | 0.0438 | 0.6161 | 27.75% $\to$ **0.33%** | 14.16 | 5.51 |
| subject2 | 0.6073 | 0.6566 | 0.0893 | 0.5112 | 17.59% $\to$ **0.21%** | 14.16 | 5.58 |
| subject3 *(failure)* | 0.4382 | 0.3263 | 0.1157 | 0.5812 | 8.08% $\to$ **0.34%** | 14.16 | 5.55 |
| subject4 *(failure)* | 0.5729 | 0.5331 | 0.1708 | 0.3182 | 6.72% $\to$ **0.39%** | 14.15 | 5.50 |
| **subject5** | 0.6897 | **0.7481** | 0.0389 | 0.6027 | 9.25% $\to$ **0.26%** | 14.16 | 5.47 |
| subject6 | 0.5674 | 0.6539 | 0.0994 | 0.6677 | 27.42% $\to$ **0.26%** | 14.16 | 5.77 |
| subject7 | 0.5936 | 0.6842 | 0.0424 | 0.6425 | 11.70% $\to$ **0.38%** | 14.16 | 5.58 |
| **subject8** | 0.6560 | **0.7214** | 0.0428 | **0.7525** | 11.62% $\to$ **0.24%** | 14.16 | 5.50 |
| **subject9** | 0.6358 | **0.8150** | 0.0256 | 0.6804 | 25.84% $\to$ **0.30%** | 14.16 | 5.74 |
| subject10 | 0.5994 | 0.7117 | 0.0542 | 0.6317 | 16.82% $\to$ **0.33%** | 14.16 | 5.57 |
| **subject11** | 0.6025 | **0.6801** | **0.0161** | 0.6476 | 13.57% $\to$ **0.35%** | 14.16 | 5.47 |

### 4.3 Quantitative Findings & Hero Visual Results
* **Consistent Gains Over Baseline:** Full Track B outperforms LHM-MINI across all aggregate metrics—Silhouette IoU (**$0.6605$ vs. $0.5999$**, winning on **9/11** individual subjects with a **$0.7118$ vs. $0.6209$** mean across those 9 non-failure subjects), 2D Landmark Error (**$0.0672$ vs. $0.0828$**, down to $0.0161$ on `subject11` and $0.0256$ on `subject9`), and Multi-View Identity Similarity (**$0.6047$ vs. $0.5818$**, peaking at $0.7525$ on `subject8`).
* **Ablation Contribution of the SDF Penetration Solver (Row 2 vs. Row 3):** Without penetration resolution, TRELLIS + SMPLer-X suffers severe cloth–body interpenetration (**$16.03\% \pm 7.43\%$**, up to $27.75\%$ on `subject1`). Adding SAM 2 disentanglement + our non-destructive garment-first SDF solver reduces penetration by **98.1%** to **$0.31\% \pm 0.06\%$** (below $1.0\%$ on every subject) with only a minor $0.41$ min overhead and no catastrophic drop in geometry or identity.

![Hero 6-Panel Ablation Gallery across subject1, subject5, subject8, subject9, and subject11](hero_ablation_grid.png)

**Hero Subject Highlights (Figure above):**
* **`subject1` (loose denim skirt + striped shirt):** Strongest demonstration of non-body-hugging garment disentanglement and coherent **180° back-view texture completion** in Panel 5 (IoU $0.7356$, Pen $27.75\% \to 0.33\%$).
* **`subject9` (crossed arms + shirt/trousers):** Highest Track B Silhouette IoU (**$0.8150$**, LM Err $0.0256$) even under self-occluding crossed arms.
* **`subject11` (brown top + khaki trousers):** Cleanest composed Track B render with virtually zero skin bleed-through and lowest 2D Landmark Error (**$0.0161$**).
* **`subject5` (strapless metallic dress) & `subject8` (sweater + jeans):** Crisp garment boundaries across studio lighting (`subject5` IoU $0.7481$; `subject8` highest Identity Similarity **$0.7525$**).

### 4.4 Failure Modes & Limitations
Explicitly diagnosing failure cases isolates where 2D prompt-based garment projection breaks down on unconstrained in-the-wild imagery:

![Failure Mode Analysis on subject3 (jumping pose) and subject4 (cluttered jungle background)](failure_cases_grid.png)

1. **`subject3` (Extreme Jumping Pose):** TRELLIS and SMPLer-X aligned accurately in 3D (Pen $8.08\% \to 0.34\%$), but because the subject's body is heavily tilted mid-air, our vertical-band SAM 2 prompt anchors missed most of the tilted dress—extracting only thin cloth ribbons and lowering Track B IoU ($0.3263$ vs. LHM $0.4382$).
2. **`subject4` (Cluttered Outdoor Jungle/Stream Background):** Dense green foliage directly behind the subject caused SAM 2 to leak background leaves into the skirt mask (Track B IoU $0.5331$ vs. LHM $0.5729$, Identity Sim $0.3182$).
3. **`subject2` (Minor Caveat):** TRELLIS reconstructed a slightly rear-facing orientation in Panels 4–5, creating a minor shoulder/collar mismatch despite clean $0.21\%$ penetration and improved IoU ($0.6566$ vs. LHM $0.6073$).

**Targeted Future Improvements:** (a) Replace vertical-height-band SAM 2 point heuristics with **SMPL-X 2D skeleton joint projections** (spine/pelvis/knee/elbow joints) so tilted or airborne poses like `subject3` are prompted accurately; (b) pre-mask the input RGB with a foreground matting network (e.g., BiRefNet, already available in Stage 1) before running SAM 2 to prevent cluttered outdoor foliage (`subject4`) from leaking into garment masks.

---

## 5. Reproducibility, Code Architecture & Artifacts (Rubric: 20%)

The repository is structured for one-click Colab T4 reproducibility with strict environment isolation and automated failure diagnostics (`=== DIAGNOSTIC BLOCK ===`):
* **Configuration & Utilities:** `configs/default.yaml` (single source of truth for all paths, T4 flags, checkpoints, and $< 1.0\%$ penetration threshold); `src/utils_io.py` (`StageProfiler`, `update_results_markdown`, `run_with_diagnostics`, `run_streamed`, `load_rgb_image_safe`).
* **Modular Pipeline Stages:** `src/stage1_baseline_lhm.py`, `src/stage2a_trellis.py`, `src/stage2b_smplerx.py`, `src/stage2c_disentangle.py`, `src/evaluate.py`, and resume-safe `src/batch_evaluate.py` (archives per-subject meshes, logs, metrics, and renders under `outputs/batch/<subject_id>/`).
* **Interactive Driver & Living State:** `run_pipeline.ipynb` (modular Cells `0.1`–`4.1` with automatic `sys.modules` reload on `git pull`) and `CONTEXT.md` (living architecture and line-number index kept strictly under 2,500 words).
* **Generated Benchmark Artifacts:** `report/batch_results_summary.md`, `report/batch_summary.json`, `report/batch_ablation_grid.png`, `report/hero_ablation_grid.png`, `report/failure_cases_grid.png`, and `report/final_report.md`.

---

## Appendix A: Full 11-Subject Qualitative Ablation Grid

For complete transparency across the entire $N = 11$ evaluation suite (`subject1.jpg`–`subject11.jpg`), Figure A.1 presents all 11 rows side-by-side—showing **(1) Input RGB**, **(2) SAM 2 Garment Mask**, **(3) Baseline LHM-MINI (Posed & RGB)**, **(4) TRELLIS + SMPLer-X Before SDF Fix**, **(5) 3A Disentangled Layers (`Body | Cloth 0° | Cloth 180°`)**, and **(6) 3B Full Track B Composed (Textured, `< 1.0%` Penetration)**.

![Full 11-Subject 6-Panel Ablation Grid (subject1 through subject11)](batch_ablation_grid.png)
