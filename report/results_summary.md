# Monocular 3D Human Uplifting (Track B) — Results Summary

## Stage Execution Log

| Stage | Status | Peak VRAM (GB) | Runtime (s) | Key Metrics / Notes | Updated (UTC) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| Stage 0 (Smoke Test) | PASSED | 0.002 | 0.24 | Device=Tesla T4; scaffold & utils verified | 2026-12-14 00:48 UTC |
| Stage 1 (LHM-MINI Baseline) | PASSED | 14.157 | 124.40 | model=LHM-MINI; V=9,982, F=19,940; out=outputs/stage1_lhm/baseline_mesh.obj | 2026-12-14 06:07 UTC |
| Stage 2A (TRELLIS 3D Prior) | PASSED | 9.993 | 150.16 | ckpt=microsoft/TRELLIS-image-large; V=3,308, F=4,414; out=outputs/stage2a_trellis/trellis_full.obj | 2026-12-14 06:09 UTC |
| Stage 2B (SMPLer-X + Alignment) | PASSED | 10.632 | 34.07 | model=smpler_x_s32; V=10,475, F=20,908; IoU=0.686, chamfer=0.0155 | 2026-12-14 06:10 UTC |
| Stage 2C (SAM 2 + SDF Fix) | PASSED | 0.882 | 19.53 | garment_F=7,368; penetration: 13.57% -> 0.35% (max_body=6.15cm) | 2026-12-14 06:10 UTC |
| Stage 3 (Evaluation & Ablation) | PASSED | 0.048 | 29.31 | Total=5.47m (<20m); PeakVRAM=14.16GB (<=15GB); Pen=13.57%->0.35% | 2026-12-14 06:11 UTC |

## Quantitative Ablation Table

| Method Variant | Silhouette IoU ↑ | 2D Landmark Err ↓ | Identity Sim ↑ | Penetration Rate ↓ | Peak VRAM (GB) | Runtime (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | 0.6025 | 0.0500 | 0.6874 | N/A (single mesh) | 14.16 | 2.07 |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | 0.7717 | 0.0171 | 0.6916 | 13.57% | 10.63 | 3.07 |
| **3. Full Track B (Disentangled + SDF Fix)** | 0.6801 | 0.0161 | 0.6476 | **0.35%** | 10.63 | 3.40 (5.47 total) |
