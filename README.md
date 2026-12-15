Monocular 3D Human Uplifting — Track B (Garment Disentanglement)

Reconstructs a clothed 3D human from a single RGB image on a free NVIDIA T4 (16 GB VRAM) GPU in under 20 minutes, comparing a feed-forward baseline (LHM-MINI) against a garment-disentangled Track B pipeline (TRELLIS + SMPLer-X + SAM 2 + signed-distance penetration optimization targeting cloth–body penetration < 1.0%).

Repository Structure

Show Code
Download diagram SVG

Isolated Model Environments

Upstream dependencies conflict across the four models, so run_pipeline.ipynb executes each model in its own isolated environment via subprocess and exchanges .obj, .png, .npz, and .json files through outputs/:

Stage	Model	Environment	Key T4 (16 GB) Setting
Stage 1
	3DAIGC/LHM-MINI	env_lhm (Python 3.10, CUDA 11.8 / 12.1)	Low-VRAM mode (app_motion_ms.py / LHM-MINI)
Stage 2A
	microsoft/TRELLIS-image-large	trellis (Python >= 3.8, PyTorch 2.4.0, CUDA 11.8 / 12.2)	ATTN_BACKEND=xformers, SPCONV_ALGO=native (no --flash-attn)
Stage 2B
	SMPLer-X (smpler_x_s32 / smpler_x_b32)	smplerx (Python 3.8, PyTorch 1.12.0, CUDA 11.3, mmcv-full==1.7.1)	Small/base checkpoint variant
Stage 2C
	SAM 2 (sam2.1_hiera_tiny / sam2.1_hiera_small)	env_sam2 (Python >= 3.10, PyTorch >= 2.5.1)	torch.float16 autocast (no bfloat16 on Turing)


How to Reproduce in Google Colab


1. Open the Notebook from GitHub

1. Open Google Colab (colab.research.google.com).
2. Select File -> Open notebook -> GitHub.
3. Enter Saatvik-Sinha/monocular-3d-garment-uplifting and open run_pipeline.ipynb.

2. Select a T4 GPU Runtime

1. Click Runtime -> Change runtime type.
2. Set Hardware accelerator to T4 GPU (16 GB VRAM) and click Save.

3. Configure the GH_TOKEN Colab Secret

Cell 0 clones https://github.com/Saatvik-Sinha/monocular-3d-garment-uplifting.git using google.colab.userdata.get("GH_TOKEN") so the notebook runs without interactive prompts:
1. On GitHub, go to Settings -> Developer settings -> Personal access tokens -> Tokens (classic) and click Generate new token (classic).
2. Set a short expiration (for example, 7 days), leave scopes unchecked (read-only access is sufficient once the repository is public), and copy the generated token.
3. In Colab, click the Key (Secrets) icon in the left sidebar.
4. Add a secret named GH_TOKEN, paste the token as its value, and toggle Notebook access ON.

4. Prepare Input Images and Upstream Checkpoints

• Default input RGB image(s) are read from data/input/. To test a custom image, upload an RGB .png or .jpg into data/input/ after Cell 0 clones the repository.
• Verify the external checkpoint paths configured in configs/default.yaml before running Stages 1 and 2B:
	• Stage 1 (LHM): Ensure LHM_prior_model.tar is extracted under ./pretrained_models/ alongside the Hugging Face 3DAIGC/LHM-MINI weights.
	• Stage 2B (SMPLer-X): Confirm SMPLERX_REPO_URL in configs/default.yaml points to the SMPLer-X repository, and place the checkpoint (smpler_x_s32.pth.tar or smpler_x_b32.pth.tar), detector/pose weights, and SMPL-X body model files (SMPLX_NEUTRAL.npz, SMPLX_MALE.npz, SMPLX_FEMALE.npz, SMPLX_NEUTRAL.pkl, SMPLX_to_J14.pkl, MANO_SMPLX_vertex_ids.pkl, SMPL-X__FLAME_vertex_ids.npy) in the expected SMPLer-X directories.

5. Run Stages Sequentially

Run the cells in order without restarting or reloading the browser tab between stages (each environment install cell only needs to run once per active Colab session):
1. Cell 0 (Stage 0 — Setup & Smoke Test): Clones/pulls the repository, verifies the T4 GPU with nvidia-smi, installs requirements.txt, and tests StageProfiler and run_with_diagnostics().
2. Stage 1 (src/stage1_baseline_lhm.py): Installs env_lhm, reconstructs the clothed baseline mesh, and writes outputs/stage1_lhm/baseline_mesh.obj.
3. Stage 2A (src/stage2a_trellis.py): Installs trellis, runs microsoft/TRELLIS-image-large, and exports outputs/stage2a_trellis/trellis_full.glb and outputs/stage2a_trellis/trellis_full.obj.
4. Stage 2B (src/stage2b_smplerx.py): Installs smplerx, estimates SMPL-X parameters, aligns the body to trellis_full.obj, and writes outputs/stage2b_smplerx/inner_body.obj and alignment_transform.json.
5. Stage 2C (src/stage2c_disentangle.py): Installs env_sam2, segments the outer garment into outputs/stage2c_disentangle/garment_mask.png, separates garment_layer.obj, and optimizes inward body vertex offsets into inner_body_opt.obj targeting < 1.0% cloth–body penetration.
6. Stage 3 (src/evaluate.py): Computes Silhouette IoU, 2D landmark reprojection error, multi-view identity similarity (yaw angles +-15 and +-30 degrees), cloth penetration rate, peak VRAM, and runtime, updating report/results_summary.md.
7. Batch Cell (Optional): Runs the full pipeline across all 11 images in data/input/ once single-image verification passes.

Inspecting Outputs and Troubleshooting

• Metrics and Ablation Table: Open report/results_summary.md to compare (1) Baseline (LHM-MINI), (2) TRELLIS + SMPLer-X before penetration optimization, and (3) Full Track B after signed-distance penetration optimization.
• 3D Meshes: Download .obj and .glb files from outputs/ and inspect them in Blender or MeshLab.
• Diagnostics: Every stage cell runs inside run_with_diagnostics(), which prints a === DIAGNOSTIC BLOCK === containing the stage name, file path, function name, line number, peak VRAM, and traceback if an error occurs.