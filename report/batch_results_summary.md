# Batch Evaluation Summary — Monocular 3D Human Uplifting (Track B)

- **Updated:** 2026-12-16 20:22 UTC
- **Subjects Completed:** 11 / 11
- **Overall Peak VRAM:** 14.16 GB (`<= 15.0 GB` T4 cap)
- **Mean Per-Subject Total Runtime:** 7.34 min (`< 20.0 min` budget)
- **Mean Track B Penetration Rate:** 0.01% (max 0.08%, target `< 1.0%`)

## Aggregate 3-Row Ablation Table (Mean +/- Std across N=11 Subjects)

| Method Variant | Silhouette IoU ↑ | 2D Landmark Err ↓ | Identity Sim ↑ | Penetration Rate ↓ | Peak VRAM (GB) | Runtime (min/subj) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | 0.5569 +/- 0.0771 | 0.1166 +/- 0.0607 | 0.5729 +/- 0.1259 | N/A (single mesh) | 14.16 | 1.99 +/- 0.02 |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | 0.7033 +/- 0.1663 | 0.0798 +/- 0.0707 | 0.6415 +/- 0.1473 | 22.15 +/- 10.59% | 12.45 | 4.23 +/- 0.41 |
| **3. Full Track B (Disentangled + SDF Fix)** | 0.6989 +/- 0.1622 | 0.0813 +/- 0.0720 | 0.6377 +/- 0.1534 | **0.01 +/- 0.02%** | 12.45 | 5.36 +/- 0.66 |

## Per-Subject Breakdown

| Subject | LHM IoU | Track B IoU | Track B LM Err | Track B ID Sim | Pen Before -> After | Peak VRAM (GB) | Total Min |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| subject1 | 0.6368 | 0.8421 | 0.0354 | 0.7502 | 18.43% -> **0.04%** | 14.16 | 7.15 |
| subject2 | 0.6155 | 0.7382 | 0.0463 | 0.4968 | 9.16% -> **0.00%** | 14.16 | 7.20 |
| subject3 | 0.4367 | 0.4288 | 0.2373 | 0.5543 | 5.66% -> **0.00%** | 14.16 | 7.07 |
| subject4 | 0.3871 | 0.4300 | 0.1989 | 0.2989 | 23.73% -> **0.00%** | 14.15 | 7.90 |
| subject5 | 0.5295 | 0.5864 | 0.1054 | 0.5291 | 13.27% -> **0.00%** | 14.16 | 7.08 |
| subject6 | 0.5417 | 0.6014 | 0.1111 | 0.5734 | 12.30% -> **0.00%** | 14.16 | 9.33 |
| subject7 | 0.5516 | 0.8065 | 0.0288 | 0.6800 | 37.19% -> **0.08%** | 14.16 | 6.94 |
| subject8 | 0.5932 | 0.6535 | 0.0684 | 0.7919 | 28.59% -> **0.00%** | 14.16 | 6.97 |
| subject9 | 0.6390 | 0.8668 | 0.0327 | 0.8148 | 34.91% -> **0.00%** | 14.16 | 7.02 |
| subject10 | 0.5965 | 0.8960 | 0.0116 | 0.7466 | 25.64% -> **0.00%** | 14.16 | 7.11 |
| subject11 | 0.5978 | 0.8381 | 0.0182 | 0.7790 | 34.77% -> **0.00%** | 14.16 | 7.00 |