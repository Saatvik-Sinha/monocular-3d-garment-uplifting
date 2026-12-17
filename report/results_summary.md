# Monocular 3D Human Uplifting (Track B) — Results Summary

## Stage Execution Log

| Stage | Status | Peak VRAM (GB) | Runtime (s) | Key Metrics / Notes | Updated (UTC) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| Stage 0 (Smoke Test) | PASSED | 0.002 | 0.36 | Device=Tesla T4; scaffold & utils verified | 2026-12-16 17:00 UTC |
| Stage 1 (LHM-MINI Baseline) | PASSED | 14.153 | 178.44 | model=LHM-MINI; V=11,076, F=22,068; out=outputs/stage1_lhm/baseline_mesh.obj | 2026-12-16 18:10 UTC |
| Stage 2A (TRELLIS 3D Prior) | PASSED | 10.009 | 241.96 | ckpt=microsoft/TRELLIS-image-large; V=20,956, F=34,434; out=outputs/stage2a_trellis/trellis_full.obj | 2026-12-16 18:38 UTC |
| Stage 2B (SMPLer-X + Alignment) | PASSED | 11.097 | 44.47 | model=smpler_x_b32; V=10,475, F=20,908; IoU=0.742, chamfer=0.0293 | 2026-12-16 18:43 UTC |
| Stage 2C (SAM 2 + SDF Fix) | PASSED | 1.122 | 56.59 | ckpt=sam2.1_hiera_base_plus.pt; mv=6v; garment_F=10,252; pen: 13.07% -> 0.00% (body_disp=0.00cm) | 2026-12-16 18:47 UTC |
| Stage 3 (Evaluation & Ablation) | PASSED | 0.048 | 71.45 | Total=8.69m (<20m); PeakVRAM=14.15GB (<=15GB); Pen=13.07%->0.00% | 2026-12-16 18:48 UTC |

## Quantitative Ablation Table

| Method Variant | Silhouette IoU ↑ | 2D Landmark Err ↓ | Identity Sim ↑ | Penetration Rate ↓ | Peak VRAM (GB) | Runtime (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (LHM-MINI)** | 0.6365 | 0.0644 | 0.5810 | N/A (single mesh) | 14.15 | 2.97 |
| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | 0.8343 | 0.0326 | 0.7379 | 13.07% | 11.10 | 4.77 |
| **3. Full Track B (Disentangled + SDF Fix)** | 0.8296 | 0.0376 | 0.7600 | **0.00%** | 11.10 | 5.72 (8.69 total) |