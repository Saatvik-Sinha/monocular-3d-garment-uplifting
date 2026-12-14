# Batch Evaluation Summary — Monocular 3D Human Uplifting (Track B)

- **Updated:** 2026-12-14 06:11 UTC
- **Subjects Completed:** 11 / 11
- **Overall Peak VRAM:** 14.16 GB (`<= 15.0 GB` T4 cap)
- **Mean Per-Subject Total Runtime:** 5.57 min (`< 20.0 min` budget)
- **Mean Track B Penetration Rate:** 0.31% (max 0.39%, target `< 1.0%`)

## Aggregate 3-Row Ablation Table (Mean +/- Std across N=11 Subjects)

| Method Variant | Silhouette IoU ↑ | 2D Landmark Err ↓ | Identity Sim ↑ | Penetration Rate ↓ | Peak VRAM (GB) | Runtime (min/subj) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | 0.5999 +/- 0.0617 | 0.0828 +/- 0.0393 | 0.5818 +/- 0.1145 | N/A (single mesh) | 14.16 | 2.05 +/- 0.02 |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | 0.7197 +/- 0.1352 | 0.0482 +/- 0.0361 | 0.6374 +/- 0.1188 | 16.03 +/- 7.43% | 12.10 | 3.10 +/- 0.07 |
| **3. Full Track B (Disentangled + SDF Fix)** | 0.6605 +/- 0.1252 | 0.0672 +/- 0.0444 | 0.6047 +/- 0.1075 | **0.31 +/- 0.06%** | 12.10 | 3.51 +/- 0.10 |

## Per-Subject Breakdown

| Subject | LHM IoU | Track B IoU | Track B LM Err | Track B ID Sim | Pen Before -> After | Peak VRAM (GB) | Total Min |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| subject1 | 0.6366 | 0.7356 | 0.0438 | 0.6161 | 27.75% -> **0.33%** | 14.16 | 5.51 |
| subject2 | 0.6073 | 0.6566 | 0.0893 | 0.5112 | 17.59% -> **0.21%** | 14.16 | 5.58 |
| subject3 | 0.4382 | 0.3263 | 0.1157 | 0.5812 | 8.08% -> **0.34%** | 14.16 | 5.55 |
| subject4 | 0.5729 | 0.5331 | 0.1708 | 0.3182 | 6.72% -> **0.39%** | 14.15 | 5.50 |
| subject5 | 0.6897 | 0.7481 | 0.0389 | 0.6027 | 9.25% -> **0.26%** | 14.16 | 5.47 |
| subject6 | 0.5674 | 0.6539 | 0.0994 | 0.6677 | 27.42% -> **0.26%** | 14.16 | 5.77 |
| subject7 | 0.5936 | 0.6842 | 0.0424 | 0.6425 | 11.70% -> **0.38%** | 14.16 | 5.58 |
| subject8 | 0.6560 | 0.7214 | 0.0428 | 0.7525 | 11.62% -> **0.24%** | 14.16 | 5.50 |
| subject9 | 0.6358 | 0.8150 | 0.0256 | 0.6804 | 25.84% -> **0.30%** | 14.16 | 5.74 |
| subject10 | 0.5994 | 0.7117 | 0.0542 | 0.6317 | 16.82% -> **0.33%** | 14.16 | 5.57 |
| subject11 | 0.6025 | 0.6801 | 0.0161 | 0.6476 | 13.57% -> **0.35%** | 14.16 | 5.47 |
