"""Stage 2B: Inner Body Prior — SMPLer-X Wrapper & Cross-Model 3D Alignment.

Invokes SMPLer-X (``smpler_x_s32``, T4-friendly 32M variant) inside the isolated
``smplerx`` Conda environment (Python 3.8, PyTorch 1.12.0+cu113, mmcv-full 1.7.1)
via subprocess, monitors true subprocess peak GPU VRAM via ``nvidia-smi``,
discovers exported SMPL-X mesh/parameter files, and aligns the SMPL-X inner body
inside ``outputs/stage2a_trellis/trellis_full.obj`` using:
  1. Centroid + unit-height normalization,
  2. Exhaustive 24-orientation canonical 90-degree SO(3) axis-flip search,
  3. Trimmed Umeyama similarity ICP (closest 70% correspondences so loose
     garments do not bias inner-body alignment).

Exports ``outputs/stage2b_smplerx/inner_body.obj`` and
``outputs/stage2b_smplerx/alignment_transform.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.stage1_baseline_lhm import (
    SubprocessVRAMMonitor,
    build_isolated_env,
    discover_exported_mesh,
    resolve_input_image,
    snapshot_mesh_files,
)
from src.utils_io import (
    DEFAULT_CONFIG_PATH,
    StageProfiler,
    ensure_dir,
    load_config,
    run_with_diagnostics,
    update_results_markdown,
)

PARAM_EXTENSIONS = (".npz", ".pkl")


def stage_single_frame_input(input_image: Path, frames_dir: Path) -> Path:
    """Save input RGB image as ``000001.jpg`` for SMPLer-X single-frame inference."""
    from PIL import Image

    ensure_dir(frames_dir)
    for old in frames_dir.iterdir():
        if old.is_file():
            old.unlink()

    frame_path = frames_dir / "000001.jpg"
    img = Image.open(str(input_image)).convert("RGB")
    img.save(str(frame_path), format="JPEG", quality=95)
    return frame_path


def discover_smplerx_params(search_dirs: Iterable[Path]) -> List[Path]:
    """Glob exported SMPL-X parameter files (.npz / .pkl) under search_dirs."""
    found: List[Path] = []
    for root in search_dirs:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in PARAM_EXTENSIONS:
                found.append(path.resolve())
    found.sort(key=lambda p: -p.stat().st_mtime)
    return found


def _generate_canonical_rotations() -> List[Any]:
    """Return all 24 proper 90-degree rotation matrices of the cube in SO(3)."""
    import numpy as np

    rotations: List[Any] = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            for row, (col, sgn) in enumerate(zip(perm, signs)):
                mat[row, col] = sgn
            if np.linalg.det(mat) > 0.5:
                rotations.append(mat)
    return rotations


def _bbox_iou_3d(verts_a: Any, verts_b: Any) -> float:
    """Compute 3D axis-aligned bounding-box IoU between two (N, 3) vertex arrays."""
    import numpy as np

    min_a, max_a = verts_a.min(axis=0), verts_a.max(axis=0)
    min_b, max_b = verts_b.min(axis=0), verts_b.max(axis=0)

    inter_min = np.maximum(min_a, min_b)
    inter_max = np.minimum(max_a, max_b)
    inter_dims = np.maximum(inter_max - inter_min, 0.0)
    inter_vol = float(np.prod(inter_dims))

    vol_a = float(np.prod(np.maximum(max_a - min_a, 1e-8)))
    vol_b = float(np.prod(np.maximum(max_b - min_b, 1e-8)))
    union_vol = vol_a + vol_b - inter_vol
    return inter_vol / max(union_vol, 1e-12)


def _symmetric_chamfer(pts_a: Any, pts_b: Any, tree_b: Any) -> float:
    """Compute mean symmetric nearest-neighbor distance between two point sets."""
    import numpy as np
    from scipy.spatial import cKDTree

    d_a2b, _ = tree_b.query(pts_a, workers=-1)
    tree_a = cKDTree(pts_a)
    d_b2a, _ = tree_a.query(pts_b, workers=-1)
    return float(0.5 * (np.mean(d_a2b) + np.mean(d_b2a)))


def _umeyama_similarity(src_pts: Any, dst_pts: Any) -> Tuple[float, Any, Any]:
    """Closed-form Umeyama similarity transform (s, R, t) with det(R) = +1."""
    import numpy as np

    mu_src = src_pts.mean(axis=0)
    mu_dst = dst_pts.mean(axis=0)
    x = src_pts - mu_src
    y = dst_pts - mu_dst

    var_src = float(np.mean(np.sum(x * x, axis=1)))
    if var_src < 1e-12:
        return 1.0, np.eye(3, dtype=np.float64), (mu_dst - mu_src)

    cov = (y.T @ x) / float(len(src_pts))
    u, singular_vals, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[2] = -1.0

    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(singular_vals * d) / var_src)
    scale = float(np.clip(scale, 0.5, 2.0))
    trans = mu_dst - scale * (rot @ mu_src)
    return scale, rot, trans


def _subsample_points(verts: Any, max_points: int = 2500) -> Any:
    """Deterministically subsample vertices to at most max_points."""
    import numpy as np

    n = len(verts)
    if n <= max_points:
        return verts
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return verts[idx]


def align_smplx_to_trellis(
    raw_smplx_path: Path,
    trellis_obj_path: Path,
    target_inner_body_path: Path,
    transform_json_path: Path,
    icp_iters: int = 35,
    trim_ratio: float = 0.70,
) -> Dict[str, Any]:
    """Align raw SMPL-X mesh inside ``trellis_full.obj`` and export ``inner_body.obj``."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree

    if not raw_smplx_path.is_file():
        raise FileNotFoundError(f"Raw SMPL-X mesh not found: {raw_smplx_path}")
    if not trellis_obj_path.is_file():
        raise FileNotFoundError(f"TRELLIS target mesh not found: {trellis_obj_path}")

    src_mesh = trimesh.load(str(raw_smplx_path), force="mesh")
    tgt_mesh = trimesh.load(str(trellis_obj_path), force="mesh")

    if isinstance(src_mesh, trimesh.Scene):
        src_mesh = trimesh.util.concatenate(list(src_mesh.geometry.values()))
    if isinstance(tgt_mesh, trimesh.Scene):
        tgt_mesh = trimesh.util.concatenate(list(tgt_mesh.geometry.values()))

    v_src_orig = np.asarray(src_mesh.vertices, dtype=np.float64)
    v_tgt = np.asarray(tgt_mesh.vertices, dtype=np.float64)
    if len(v_src_orig) == 0 or len(v_tgt) == 0:
        raise ValueError("Source SMPL-X or target TRELLIS mesh has 0 vertices.")

    # Step 1: Bounding-box center & full-body height normalization
    # (Using bbox midpoint rather than vertex mean prevents dense skirts/coats from
    # pulling the SMPL-X head downward relative to the TRELLIS head/feet.)
    src_bbox_center = 0.5 * (v_src_orig.max(axis=0) + v_src_orig.min(axis=0))
    tgt_bbox_center = 0.5 * (v_tgt.max(axis=0) + v_tgt.min(axis=0))
    src_height = float(np.max(v_src_orig.max(axis=0) - v_src_orig.min(axis=0)))
    tgt_height = float(np.max(v_tgt.max(axis=0) - v_tgt.min(axis=0)))
    if src_height < 1e-8 or tgt_height < 1e-8:
        raise ValueError(f"Degenerate mesh height: src={src_height}, tgt={tgt_height}")

    base_scale = tgt_height / src_height
    v_src_centered = (v_src_orig - src_bbox_center) * base_scale
    v_tgt_centered = v_tgt - tgt_bbox_center

    # Step 2: Upright-preserving canonical yaw search (4 rotations around upright axis).
    # SMPLer-X exports in OpenCV camera space (-Y = up, head at min Y), whereas
    # TRELLIS (.glb -> .obj via trimesh/glTF) uses +Y = up (head at max Y).
    # Enforcing upright axis alignment prevents wide skirts/coats from flipping SMPL-X upside down.
    src_sub = _subsample_points(v_src_centered, max_points=2000)
    tgt_sub = _subsample_points(v_tgt_centered, max_points=3000)
    tree_tgt_sub = cKDTree(tgt_sub)

    src_up_axis = int(np.argmax(v_src_centered.max(axis=0) - v_src_centered.min(axis=0)))
    tgt_up_axis = int(np.argmax(v_tgt_centered.max(axis=0) - v_tgt_centered.min(axis=0)))
    all_rotations = _generate_canonical_rotations()
    # Keep only the 4 yaw rotations that map SMPLer-X -up (head) -> TRELLIS +up (head)
    rotations = [r for r in all_rotations if r[tgt_up_axis, src_up_axis] < -0.5]
    if not rotations:
        rotations = all_rotations

    best_score = float("inf")
    best_idx = 0
    best_rot = rotations[0]
    best_chamfer = float("inf")
    best_iou = 0.0

    for idx, rot in enumerate(rotations):
        cand = src_sub @ rot.T
        chamfer = _symmetric_chamfer(cand, tgt_sub, tree_tgt_sub)
        iou = _bbox_iou_3d(cand, tgt_sub)
        # Lower score is better: minimize Chamfer while rewarding high 3D bbox overlap
        score = chamfer - 0.15 * tgt_height * iou
        if score < best_score:
            best_score = score
            best_idx = idx
            best_rot = rot
            best_chamfer = chamfer
            best_iou = iou

    # Initialize cumulative similarity transform: v_aligned = s * (R @ v_orig) + t
    cum_scale = base_scale
    cum_rot = best_rot.copy()
    cum_trans = tgt_bbox_center - cum_scale * (cum_rot @ src_bbox_center)

    # Step 3: Trimmed Similarity ICP refinement with head-to-feet height lock
    # Clamping scale within [0.94, 1.03] of full-body height and keeping vertical
    # bbox center anchored prevents flared skirts from pulling SMPL-X downward.
    tree_tgt_full = cKDTree(v_tgt)
    cur_verts = (cum_scale * (v_src_orig @ cum_rot.T)) + cum_trans
    prev_err = float("inf")
    min_scale = 0.94 * base_scale
    max_scale = 1.03 * base_scale

    for _ in range(icp_iters):
        cur_sub = _subsample_points(cur_verts, max_points=3000)
        dists, nn_idx = tree_tgt_full.query(cur_sub, workers=-1)
        keep_k = max(50, int(len(cur_sub) * trim_ratio))
        keep_indices = np.argpartition(dists, keep_k - 1)[:keep_k]

        s_step, r_step, t_step = _umeyama_similarity(
            cur_sub[keep_indices], v_tgt[nn_idx[keep_indices]]
        )
        new_scale = float(np.clip(cum_scale * s_step, min_scale, max_scale))
        effective_s_step = new_scale / max(cum_scale, 1e-12)
        cum_scale = new_scale
        cum_rot = r_step @ cum_rot
        cum_trans = effective_s_step * (r_step @ cum_trans) + t_step

        # Re-anchor vertical bbox midpoint to TRELLIS head-to-feet vertical span
        cur_verts = (cum_scale * (v_src_orig @ cum_rot.T)) + cum_trans
        cur_up_mid = 0.5 * (cur_verts[:, tgt_up_axis].max() + cur_verts[:, tgt_up_axis].min())
        tgt_up_mid = float(tgt_bbox_center[tgt_up_axis])
        up_drift = cur_up_mid - tgt_up_mid
        max_drift = 0.03 * tgt_height
        if abs(up_drift) > max_drift:
            correction = up_drift - np.sign(up_drift) * max_drift
            cum_trans[tgt_up_axis] -= correction
            cur_verts[:, tgt_up_axis] -= correction

        mean_err = float(np.mean(dists[keep_indices]))
        if abs(prev_err - mean_err) < 1e-5:
            break
        prev_err = mean_err

    final_chamfer = _symmetric_chamfer(
        _subsample_points(cur_verts, 2000),
        tgt_sub + tgt_bbox_center,
        cKDTree(tgt_sub + tgt_bbox_center),
    )
    final_iou = _bbox_iou_3d(cur_verts, v_tgt)

    ensure_dir(target_inner_body_path.parent)
    aligned_mesh = trimesh.Trimesh(
        vertices=cur_verts,
        faces=np.asarray(src_mesh.faces),
        process=False,
    )
    aligned_mesh.export(str(target_inner_body_path))

    transform_payload: Dict[str, Any] = {
        "convention": "v_aligned = scale * (R @ v_raw_smplx) + translation",
        "scale": round(float(cum_scale), 6),
        "rotation_matrix": [[round(float(x), 6) for x in row] for row in cum_rot],
        "translation": [round(float(x), 6) for x in cum_trans],
        "canonical_rotation_index": int(best_idx),
        "initial_chamfer": round(float(best_chamfer), 6),
        "final_chamfer": round(float(final_chamfer), 6),
        "initial_bbox_iou": round(float(best_iou), 4),
        "final_bbox_iou": round(float(final_iou), 4),
        "icp_trim_ratio": float(trim_ratio),
        "num_vertices": int(len(aligned_mesh.vertices)),
        "num_faces": int(len(aligned_mesh.faces)),
    }
    ensure_dir(transform_json_path.parent)
    transform_json_path.write_text(json.dumps(transform_payload, indent=2), encoding="utf-8")
    return transform_payload


def run_stage2b_smplerx(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_image: Optional[str | Path] = None,
    trellis_obj: Optional[str | Path] = None,
    smplerx_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Execute Stage 2B (SMPLer-X inner body prior + 3D alignment to TRELLIS)."""
    cfg = load_config(config_path)
    stage_cfg = cfg["stage2b_smplerx"]
    hw_cfg = cfg["hardware"]

    resolved_input = resolve_input_image(cfg, input_image=input_image)
    resolved_trellis_obj = Path(trellis_obj or cfg["stage2a_trellis"]["output_obj"]).resolve()
    if not resolved_trellis_obj.is_file():
        raise FileNotFoundError(
            f"Stage 2A mesh not found at {resolved_trellis_obj}. Complete Stage 2A first."
        )

    resolved_smplerx_dir = Path(smplerx_dir or stage_cfg["smplerx_dir"]).resolve()
    main_dir = resolved_smplerx_dir / "main"
    if not (main_dir / "inference.py").is_file():
        raise FileNotFoundError(
            f"SMPLer-X main/inference.py not found under {resolved_smplerx_dir}. "
            "Run Cell 2B.2 in run_pipeline.ipynb first."
        )

    env_name = cfg["environments"]["smplerx"]
    conda_root = stage_cfg["conda_root"]
    out_dir = ensure_dir(cfg["paths"]["stage2b_smplerx"])
    frames_dir = ensure_dir(out_dir / "input_frames")
    results_dir = ensure_dir(out_dir / "smplerx_raw_results")
    log_path = (out_dir / "smplerx_run.log").resolve()

    raw_smplx_out = Path(stage_cfg["output_raw_smplx"]).resolve()
    inner_body_out = Path(stage_cfg["output_inner_body"]).resolve()
    transform_json = Path(stage_cfg["alignment_transform"]).resolve()
    metadata_path = Path(stage_cfg["metadata_json"]).resolve()

    staged_frame = stage_single_frame_input(resolved_input, frames_dir)
    print(f"[Stage 2B] Staged single frame: {resolved_input} -> {staged_frame}")

    # Guard unused top-level `smpl = SMPL()` in SMPLer-X/common/utils/human_models.py
    # when only SMPL-X body models are present (inference.py only uses `smpl_x`).
    smpl_dir = resolved_smplerx_dir / "common" / "utils" / "human_model_files" / "smpl"
    hm_py = resolved_smplerx_dir / "common" / "utils" / "human_models.py"
    if not smpl_dir.is_dir() and hm_py.is_file():
        hm_text = hm_py.read_text(encoding="utf-8")
        if "\nsmpl = SMPL()\n" in hm_text and "try:\n    smpl = SMPL()" not in hm_text:
            hm_text = hm_text.replace(
                "\nsmpl = SMPL()\n",
                "\ntry:\n    smpl = SMPL()\nexcept Exception:\n    smpl = None\n",
                1,
            )
            hm_py.write_text(hm_text, encoding="utf-8")
            print("[Stage 2B] Guarded optional `smpl = SMPL()` in human_models.py (SMPL-X only mode).")

    sub_env = build_isolated_env(conda_root=conda_root, env_name=env_name)
    sub_env["PYTHONPATH"] = f"{resolved_smplerx_dir}:{sub_env.get('PYTHONPATH', '')}"

    # Ensure mmdet_faster_rcnn_r50_fpn_coco.py exists under pretrained_models/mmdet/
    mmdet_dir = ensure_dir(resolved_smplerx_dir / "pretrained_models" / "mmdet")
    mmdet_cfg = mmdet_dir / "mmdet_faster_rcnn_r50_fpn_coco.py"
    if not mmdet_cfg.is_file():
        local_matches = list(resolved_smplerx_dir.rglob("mmdet_faster_rcnn_r50_fpn_coco.py"))
        if local_matches:
            shutil.copy2(local_matches[0], mmdet_cfg)
            print(f"[Stage 2B] Copied mmdet config -> {mmdet_cfg}")
        else:
            print("[Stage 2B] Downloading mmdet_faster_rcnn_r50_fpn_coco.py from HuggingFace...")
            dl_script = (
                "from huggingface_hub import hf_hub_download; "
                "import shutil, sys; "
                "dst = sys.argv[1]; "
                "candidates = ["
                "('caizhongang/SMPLer-X', 'mmdet_faster_rcnn_r50_fpn_coco.py'), "
                "('caizhongang/SMPLer-X', 'mmdet/mmdet_faster_rcnn_r50_fpn_coco.py'), "
                "('camenduru/SMPLer-X', 'mmdet_faster_rcnn_r50_fpn_coco.py'), "
                "('camenduru/SMPLer-X', 'pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py')"
                "]; "
                "ok = False\n"
                "for repo, fn in candidates:\n"
                "    try:\n"
                "        p = hf_hub_download(repo_id=repo, filename=fn)\n"
                "        shutil.copy2(p, dst)\n"
                "        print(f'Downloaded {repo}/{fn} -> {dst}')\n"
                "        ok = True\n"
                "        break\n"
                "    except Exception:\n"
                "        pass\n"
                "if not ok:\n"
                "    sys.exit(1)\n"
            )
            subprocess.run(["python", "-c", dl_script, str(mmdet_cfg)], env=sub_env, check=True)

    # Patch torchgeometry==0.1.2 bool-tensor subtraction (`1 - mask_*`) for PyTorch 1.12
    tgm_conv = (
        Path(conda_root)
        / "envs"
        / env_name
        / "lib"
        / "python3.8"
        / "site-packages"
        / "torchgeometry"
        / "core"
        / "conversions.py"
    )
    if tgm_conv.is_file():
        tgm_text = tgm_conv.read_text(encoding="utf-8")
        if "1 - mask_d0_d1" in tgm_text:
            tgm_text = (
                tgm_text.replace("1 - mask_d0_d1", "~mask_d0_d1")
                .replace("1 - mask_d2", "~mask_d2")
                .replace("1 - mask_d0_nd1", "~mask_d0_nd1")
            )
            tgm_conv.write_text(tgm_text, encoding="utf-8")
            print("[Stage 2B] Patched torchgeometry bool-mask inversion for PyTorch 1.12.")

    # mmcv-full==1.7.1 passes verify=True to yapf.FormatCode(), removed in yapf>=0.40.2
    yapf_chk = subprocess.run(
        [
            "python",
            "-c",
            "import yapf, sys; v = tuple(int(x) for x in yapf.__version__.split('.')[:3]); sys.exit(0 if v <= (0, 40, 1) else 1)",
        ],
        env=sub_env,
        capture_output=True,
    )
    if yapf_chk.returncode != 0:
        print("[Stage 2B] Pinning yapf==0.40.1 in smplerx env for mmcv-full==1.7.1 compatibility...")
        subprocess.run(["pip", "install", "-q", "yapf==0.40.1"], env=sub_env, check=True)

    cmd = [
        "python",
        "inference.py",
        "--num_gpus",
        "1",
        "--exp_name",
        "output/demo_stage2b",
        "--pretrained_model",
        str(stage_cfg["model_name"]),
        "--agora_benchmark",
        "agora_model",
        "--img_path",
        str(frames_dir.resolve()),
        "--start",
        "1",
        "--end",
        "1",
        "--output_folder",
        str(results_dir.resolve()),
        "--save_mesh",
    ]

    search_dirs = [results_dir.resolve(), (resolved_smplerx_dir / "demo" / "results").resolve()]
    before_snapshot = snapshot_mesh_files(search_dirs)

    t0 = time.perf_counter()
    with StageProfiler(
        "Stage 2B: SMPLer-X Inner Body",
        max_vram_gb=float(hw_cfg["max_vram_gb"]),
    ) as prof:
        with SubprocessVRAMMonitor(poll_interval_sec=0.5) as vram_mon:
            print(f"[Stage 2B] Running in isolated env '{env_name}': {' '.join(cmd)}")
            with log_path.open("w", encoding="utf-8") as log_handle:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(main_dir),
                    env=sub_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line, end="")
                    log_handle.write(line)
                return_code = proc.wait()

            if return_code != 0:
                raise RuntimeError(
                    f"SMPLer-X inference.py exited with code {return_code}. "
                    f"See full log at {log_path}"
                )

    discovered_mesh = discover_exported_mesh(
        search_dirs=search_dirs,
        before_snapshot=before_snapshot,
        ignore_paths=[raw_smplx_out, inner_body_out],
    )
    shutil.copy2(discovered_mesh, raw_smplx_out)
    print(f"[Stage 2B] Discovered raw SMPL-X mesh: {discovered_mesh} -> {raw_smplx_out}")

    param_files = discover_smplerx_params(search_dirs)
    copied_params: List[str] = []
    for pfile in param_files[:3]:
        dst = out_dir / pfile.name
        if pfile.resolve() != dst.resolve():
            shutil.copy2(pfile, dst)
        copied_params.append(str(dst.resolve()))

    print("[Stage 2B] Running canonical axis-flip + trimmed ICP alignment to trellis_full.obj...")
    align_stats = align_smplx_to_trellis(
        raw_smplx_path=raw_smplx_out,
        trellis_obj_path=resolved_trellis_obj,
        target_inner_body_path=inner_body_out,
        transform_json_path=transform_json,
    )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    elapsed_min = round(elapsed_sec / 60.0, 3)
    peak_vram_gb = max(prof.peak_vram_gb, vram_mon.peak_vram_gb)

    metadata: Dict[str, Any] = {
        "stage": "Stage 2B (SMPLer-X Inner Body + Alignment)",
        "model_name": stage_cfg["model_name"],
        "checkpoint": stage_cfg["checkpoint"],
        "input_image": str(resolved_input),
        "trellis_target": str(resolved_trellis_obj),
        "raw_smplx_mesh": str(raw_smplx_out),
        "inner_body_mesh": str(inner_body_out),
        "param_files": copied_params,
        "alignment": align_stats,
        "runtime_sec": elapsed_sec,
        "runtime_min": elapsed_min,
        "peak_vram_gb": peak_vram_gb,
        "vram_monitor_samples": vram_mon.samples,
        "log_path": str(log_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    notes = (
        f"model={stage_cfg['model_name']}; V={align_stats['num_vertices']:,}, "
        f"F={align_stats['num_faces']:,}; IoU={align_stats['final_bbox_iou']:.3f}, "
        f"chamfer={align_stats['final_chamfer']:.4f}"
    )
    update_results_markdown(
        report_path=cfg["paths"]["results_markdown"],
        stage_name="Stage 2B (SMPLer-X + Alignment)",
        status="PASSED",
        peak_vram_gb=peak_vram_gb,
        runtime_sec=elapsed_sec,
        notes=notes,
    )

    print(
        f"[Stage 2B] DONE | inner_body={inner_body_out} | "
        f"V={align_stats['num_vertices']:,} F={align_stats['num_faces']:,} | "
        f"bbox_iou={align_stats['final_bbox_iou']:.3f} | "
        f"peak_vram={peak_vram_gb:.3f} GB | runtime={elapsed_sec:.2f}s"
    )
    return metadata


def main() -> None:
    """CLI entrypoint for Stage 2B wrapped in standardized diagnostic reporting."""
    parser = argparse.ArgumentParser(description="Stage 2B: SMPLer-X Inner Body + Alignment")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config")
    parser.add_argument("--input_image", default=None, help="Optional explicit RGB image path")
    parser.add_argument("--trellis_obj", default=None, help="Optional TRELLIS target OBJ path")
    parser.add_argument("--smplerx_dir", default=None, help="Optional SMPLer-X checkout dir")
    args = parser.parse_args()

    res = run_with_diagnostics(
        "Stage 2B: SMPLer-X Inner Body + Alignment",
        run_stage2b_smplerx,
        config_path=args.config,
        input_image=args.input_image,
        trellis_obj=args.trellis_obj,
        smplerx_dir=args.smplerx_dir,
    )
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
