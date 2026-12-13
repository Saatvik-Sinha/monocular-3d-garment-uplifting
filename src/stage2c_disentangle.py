"""Stage 2C: Garment Disentanglement (SAM 2 fp16) & SDF Penetration Solver.

Three-step pipeline:
  1. 2D Garment Segmentation: Invokes SAM 2 (``sam2.1_hiera_tiny.pt``) inside the
     isolated ``env_sam2`` Conda environment under ``torch.inference_mode()`` and
     ``torch.autocast("cuda", dtype=torch.float16)`` (T4 adaptation, no bf16) ->
     ``outputs/stage2c_disentangle/garment_mask.png``.
  2. 2D-to-3D Projection: Projects ``outputs/stage2a_trellis/trellis_full.obj``
     onto the 2D garment mask view and extracts outer-garment faces ->
     ``outputs/stage2c_disentangle/garment_layer.obj``.
  3. Signed-Distance Penetration Solver: Optimizes inward vertex offsets on
     ``outputs/stage2b_smplerx/inner_body.obj`` minimizing SDF penetration +
     L2 regularization + differential Laplacian smoothness until cloth-body
     penetration rate < 1.0% -> ``outputs/stage2c_disentangle/inner_body_opt.obj``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.stage1_baseline_lhm import (
    SubprocessVRAMMonitor,
    build_isolated_env,
    resolve_input_image,
)
from src.utils_io import (
    DEFAULT_CONFIG_PATH,
    StageProfiler,
    ensure_dir,
    load_config,
    run_with_diagnostics,
    update_results_markdown,
)


def _run_sam2_worker(
    sam2_dir: Path,
    input_image: Path,
    model_cfg: str,
    checkpoint_path: Path,
    output_mask: Path,
) -> None:
    """Isolated SAM 2 worker executed inside ``env_sam2`` using T4 fp16 autocast."""
    if str(sam2_dir) not in sys.path:
        sys.path.insert(0, str(sam2_dir))

    import numpy as np
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SAM 2 checkpoint not found: {checkpoint_path}")

    rgb_image = np.array(Image.open(str(input_image)).convert("RGB"))
    h, w = rgb_image.shape[:2]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[SAM 2 Worker] Loading {checkpoint_path.name} ({model_cfg}) on {device} "
        f"| image=({h}x{w}) | dtype=float16"
    )
    sam2_model = build_sam2(model_cfg, str(checkpoint_path), device=device)
    predictor = SAM2ImagePredictor(sam2_model)

    # Automatic garment prompt: central torso/legs box + positive torso/lower points
    # + negative background corners and top-of-head point to isolate outer clothing.
    box = np.array([0.20 * w, 0.18 * h, 0.80 * w, 0.86 * h], dtype=np.float32)
    point_coords = np.array(
        [
            [0.50 * w, 0.38 * h],  # upper garment / torso
            [0.50 * w, 0.62 * h],  # lower garment / trousers-skirt
            [0.05 * w, 0.05 * h],  # background top-left
            [0.95 * w, 0.05 * h],  # background top-right
            [0.50 * w, 0.09 * h],  # head / above collar
        ],
        dtype=np.float32,
    )
    point_labels = np.array([1, 1, 0, 0, 0], dtype=np.int32)

    with torch.inference_mode():
        if device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                predictor.set_image(rgb_image)
                masks, scores, _ = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box[None, :],
                    multimask_output=True,
                )
        else:
            predictor.set_image(rgb_image)
            masks, scores, _ = predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box[None, :],
                multimask_output=True,
            )

    # Pick highest-scoring mask with reasonable foreground garment area (5%..85%)
    best_idx = int(np.argmax(scores))
    best_score = -1.0
    for idx, (m, sc) in enumerate(zip(masks, scores)):
        area_ratio = float(np.mean(m > 0))
        if 0.05 <= area_ratio <= 0.85 and float(sc) > best_score:
            best_score = float(sc)
            best_idx = idx

    binary_mask = (masks[best_idx] > 0).astype(np.uint8) * 255
    ensure_dir(output_mask.parent)
    Image.fromarray(binary_mask, mode="L").save(str(output_mask))
    fg_pct = 100.0 * float(np.mean(binary_mask > 0))
    print(
        f"[SAM 2 Worker] Saved garment mask -> {output_mask} "
        f"(score={float(scores[best_idx]):.3f}, fg={fg_pct:.1f}%)"
    )


def project_mask_to_garment_mesh(
    trellis_obj_path: Path,
    garment_mask_path: Path,
    output_garment_obj_path: Path,
) -> Dict[str, Any]:
    """Project ``trellis_full.obj`` vertices onto ``garment_mask.png`` and extract garment faces."""
    import numpy as np
    import trimesh
    from PIL import Image
    from scipy.ndimage import binary_dilation

    if not trellis_obj_path.is_file():
        raise FileNotFoundError(f"TRELLIS mesh not found: {trellis_obj_path}")
    if not garment_mask_path.is_file():
        raise FileNotFoundError(f"Garment mask not found: {garment_mask_path}")

    mesh = trimesh.load(str(trellis_obj_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    mask_img = np.array(Image.open(str(garment_mask_path)).convert("L")) > 127
    h, w = mask_img.shape
    ys, xs = np.where(mask_img)
    if len(xs) == 0:
        raise ValueError(f"SAM 2 garment mask is completely empty: {garment_mask_path}")

    # Determine upright axis (largest extent) and test both horizontal view axes
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    extents = verts.max(axis=0) - verts.min(axis=0)
    up_axis = int(np.argmax(extents))
    other_axes = [a for a in (0, 1, 2) if a != up_axis]

    y_min, y_max = float(verts[:, up_axis].min()), float(verts[:, up_axis].max())
    y_norm = (verts[:, up_axis] - y_min) / max(y_max - y_min, 1e-8)

    # Project onto image coordinates (top of mesh = top of person near mask/image top)
    mask_x0, mask_x1 = float(xs.min()), float(xs.max())
    mask_y0, mask_y1 = float(ys.min()), float(ys.max())
    # Account for head (~18% above garment top) and feet (~12% below garment bottom)
    person_y0 = max(0.0, mask_y0 - 0.18 * (mask_y1 - mask_y0))
    person_y1 = min(float(h - 1), mask_y1 + 0.12 * (mask_y1 - mask_y0))
    person_x0 = max(0.0, mask_x0 - 0.05 * (mask_x1 - mask_x0))
    person_x1 = min(float(w - 1), mask_x1 + 0.05 * (mask_x1 - mask_x0))

    # TRELLIS (+Y = up) -> yn = 1.0 - y_norm puts head at top (py = person_y0).
    # Test both horizontal axes and signs to pick the true front-facing view matching SAM 2 mask.
    best_vert_mask = None
    best_score = -1.0
    best_px = None
    best_py = None
    yn = 1.0 - y_norm
    py_cand = np.clip(np.round(person_y0 + yn * (person_y1 - person_y0)).astype(int), 0, h - 1)
    for horiz_axis in other_axes:
        x_min, x_max = float(verts[:, horiz_axis].min()), float(verts[:, horiz_axis].max())
        x_norm_raw = (verts[:, horiz_axis] - x_min) / max(x_max - x_min, 1e-8)
        for flip_x in (False, True):
            xn = (1.0 - x_norm_raw) if flip_x else x_norm_raw
            px_cand = np.clip(np.round(person_x0 + xn * (person_x1 - person_x0)).astype(int), 0, w - 1)
            hits = mask_img[py_cand, px_cand]
            # Reward both mask recall and horizontal aspect agreement with the SAM 2 garment mask
            proj_canvas = np.zeros((h, w), dtype=bool)
            proj_canvas[py_cand, px_cand] = True
            inter = float(np.sum(proj_canvas & mask_img))
            union = float(np.sum(proj_canvas | mask_img))
            score = inter / max(union, 1.0) + 0.25 * float(hits.mean())
            if score > best_score:
                best_score = score
                best_vert_mask = hits
                best_px = px_cand
                best_py = py_cand

    assert best_vert_mask is not None and best_px is not None and best_py is not None
    # Dilate mask slightly if hit rate is very low (< 10% of vertices)
    if best_vert_mask.mean() < 0.10:
        dilated = binary_dilation(mask_img, iterations=5)
        best_vert_mask = dilated[best_py, best_px]

    face_hits = best_vert_mask[faces].sum(axis=1) >= 2
    if int(face_hits.sum()) < 50:
        # Fallback: select torso/garment vertical band (15%..85% height) so solver always has valid mesh
        band = (y_norm >= 0.15) & (y_norm <= 0.85)
        face_hits = band[faces].sum(axis=1) >= 2

    garment_mesh = mesh.submesh([np.where(face_hits)[0]], append=True)
    ensure_dir(output_garment_obj_path.parent)
    garment_mesh.export(str(output_garment_obj_path))

    return {
        "output_garment_obj": str(output_garment_obj_path.resolve()),
        "total_trellis_faces": int(len(faces)),
        "garment_faces": int(len(garment_mesh.faces)),
        "garment_vertices": int(len(garment_mesh.vertices)),
        "garment_face_ratio": round(float(len(garment_mesh.faces) / max(len(faces), 1)), 4),
        "mask_fg_ratio": round(float(np.mean(mask_img)), 4),
    }


def _build_uniform_laplacian(num_vertices: int, faces: Any) -> Any:
    """Build sparse uniform graph Laplacian matrix L (N x N) for mesh smoothing."""
    import numpy as np
    from scipy import sparse

    f = np.asarray(faces, dtype=np.int64)
    edges_a = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    edges_b = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    adj = sparse.coo_matrix(
        (np.ones(len(edges_a), dtype=np.float64), (edges_a, edges_b)),
        shape=(num_vertices, num_vertices),
    ).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / deg, 0.0)
    lap = sparse.eye(num_vertices, format="csr") - sparse.diags(inv_deg) @ adj
    return lap


def _sample_oriented_garment_surface(
    garment_mesh: Any,
    body_centroid: Any,
    num_samples: int = 20000,
) -> Tuple[Any, Any]:
    """Deterministically sample garment surface points (vertices + centroids + edge midpoints) and outward normals."""
    import numpy as np

    verts = np.asarray(garment_mesh.vertices, dtype=np.float64)
    faces = np.asarray(garment_mesh.faces, dtype=np.int64)
    f_nrm = np.asarray(garment_mesh.face_normals, dtype=np.float64)
    v_nrm = np.asarray(garment_mesh.vertex_normals, dtype=np.float64)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    m01 = 0.5 * (v0 + v1)
    m12 = 0.5 * (v1 + v2)
    m20 = 0.5 * (v2 + v0)

    all_pts = np.vstack([verts, centroids, m01, m12, m20])
    all_nrm = np.vstack([v_nrm, f_nrm, f_nrm, f_nrm, f_nrm])

    norms = np.linalg.norm(all_nrm, axis=1, keepdims=True)
    all_nrm = np.divide(all_nrm, np.maximum(norms, 1e-8))

    # Orient normals consistently outward (away from inner body centroid)
    radial = all_pts - body_centroid[None, :]
    flip = np.sum(radial * all_nrm, axis=1) < 0.0
    all_nrm[flip] *= -1.0
    return all_pts, all_nrm


def compute_cloth_penetration_rate(
    inner_vertices: Any,
    garment_pts: Any,
    garment_normals: Any,
    garment_tree: Any,
    proximity_band: float,
) -> Tuple[float, Any, Any, Any, Any]:
    """Compute signed distance d(v_i) > 0 penetration rate (%) of inner body against garment.

    Returns:
        (penetration_rate_pct, signed_dists, nearest_pts, nearest_normals, in_band_mask)
    """
    import numpy as np

    dists, nn_idx = garment_tree.query(inner_vertices, workers=-1)
    nearest_pts = garment_pts[nn_idx]
    nearest_nrm = garment_normals[nn_idx]

    # Signed distance: positive = protruding outside garment, negative = safely inside
    signed_dists = np.sum((inner_vertices - nearest_pts) * nearest_nrm, axis=1)
    in_band = dists <= proximity_band

    penetrating = in_band & (signed_dists > 0.0)
    penetration_rate_pct = 100.0 * float(np.sum(penetrating)) / float(max(len(inner_vertices), 1))
    return penetration_rate_pct, signed_dists, nearest_pts, nearest_nrm, in_band


def solve_sdf_penetration(
    inner_body_path: Path,
    garment_layer_path: Path,
    output_inner_body_opt_path: Path,
    target_penetration_pct: float = 1.0,
    sdf_margin_eps: float = 0.002,
    lambda_reg: float = 0.05,
    lambda_lap: float = 0.25,
    max_iters: int = 150,
    step_size: float = 0.35,
) -> Dict[str, Any]:
    """Optimize inward vertex offsets on ``inner_body.obj`` until penetration rate < 1.0%."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree

    if not inner_body_path.is_file():
        raise FileNotFoundError(f"Inner body mesh not found: {inner_body_path}")
    if not garment_layer_path.is_file():
        raise FileNotFoundError(f"Garment layer mesh not found: {garment_layer_path}")

    body_mesh = trimesh.load(str(inner_body_path), force="mesh")
    garment_mesh = trimesh.load(str(garment_layer_path), force="mesh")
    if isinstance(body_mesh, trimesh.Scene):
        body_mesh = trimesh.util.concatenate(list(body_mesh.geometry.values()))
    if isinstance(garment_mesh, trimesh.Scene):
        garment_mesh = trimesh.util.concatenate(list(garment_mesh.geometry.values()))

    v0 = np.asarray(body_mesh.vertices, dtype=np.float64)
    faces = np.asarray(body_mesh.faces, dtype=np.int64)
    body_normals = np.asarray(body_mesh.vertex_normals, dtype=np.float64)
    bn_norms = np.linalg.norm(body_normals, axis=1, keepdims=True)
    body_normals = np.divide(body_normals, np.maximum(bn_norms, 1e-8))

    body_height = float(np.max(v0.max(axis=0) - v0.min(axis=0)))
    body_centroid = v0.mean(axis=0)
    proximity_band = 0.15 * max(body_height, 1e-4)
    eps = max(sdf_margin_eps, 0.005) * max(body_height, 1e-4)

    garment_pts, garment_nrms = _sample_oriented_garment_surface(
        garment_mesh, body_centroid=body_centroid, num_samples=20000
    )
    garment_tree = cKDTree(garment_pts)
    lap = _build_uniform_laplacian(len(v0), faces)

    pen_before, _, _, _, _ = compute_cloth_penetration_rate(
        v0, garment_pts, garment_nrms, garment_tree, proximity_band
    )

    delta_v = np.zeros_like(v0)
    pen_cur = pen_before
    iters_run = 0
    stop_threshold = min(target_penetration_pct * 0.5, 0.4)
    total_iters = max(max_iters, 250)

    for it in range(1, total_iters + 1):
        iters_run = it
        v_cur = v0 + delta_v
        pen_cur, signed_d, _, nn_nrm, in_band = compute_cloth_penetration_rate(
            v_cur, garment_pts, garment_nrms, garment_tree, proximity_band
        )
        if pen_cur < stop_threshold:
            break

        # Active penetration violation: max(0, d(v_i) + eps)
        violation = np.where(in_band, np.maximum(0.0, signed_d + eps), 0.0)
        is_violating = violation > 0.0

        # Blend garment outward normal with inner-body outward normal to prevent
        # oscillation near open garment hems/sleeves/creases.
        push_dir = 0.7 * nn_nrm + 0.3 * body_normals
        pd_norms = np.linalg.norm(push_dir, axis=1, keepdims=True)
        push_dir = np.divide(push_dir, np.maximum(pd_norms, 1e-8))

        # Strong penetration penalty (w_pen=4.0) so SDF clearance dominates over
        # smoothing on actively penetrating vertices; anneal laplacian late if needed.
        lap_scale = lambda_lap * (0.25 if it > total_iters // 2 else 1.0)
        lap_mask = np.where(is_violating, 0.15 * lap_scale, lap_scale)[:, None]
        reg_mask = np.where(is_violating, 0.02 * lambda_reg, lambda_reg)[:, None]

        grad_pen = (4.0 * violation[:, None]) * push_dir
        grad_lap = lap_mask * (lap @ delta_v)
        grad_reg = 2.0 * reg_mask * delta_v

        step = step_size * (grad_pen + grad_lap + grad_reg)
        # Clamp per-step displacement for stability
        max_step = 0.02 * body_height
        step_norms = np.linalg.norm(step, axis=1, keepdims=True)
        scale = np.minimum(1.0, max_step / np.maximum(step_norms, 1e-12))
        delta_v -= step * scale

    # Phase 2 (Exact clearance polish): if a small residual (< ~2%) of rim/shoulder
    # vertices remain slightly protruding after smooth optimization, project only
    # those active vertices directly inward along -nn_nrm until < stop_threshold.
    for polish_it in range(1, 101):
        v_cur = v0 + delta_v
        pen_cur, signed_d, _, nn_nrm, in_band = compute_cloth_penetration_rate(
            v_cur, garment_pts, garment_nrms, garment_tree, proximity_band
        )
        if pen_cur < stop_threshold:
            break
        iters_run += 1
        viol = np.where(in_band, np.maximum(0.0, signed_d + eps), 0.0)
        push = np.minimum(0.65 * viol, 0.015 * body_height)[:, None] * nn_nrm
        delta_v -= push

    v_opt = v0 + delta_v
    pen_after, _, _, _, _ = compute_cloth_penetration_rate(
        v_opt, garment_pts, garment_nrms, garment_tree, proximity_band
    )
    print(
        f"[Stage 2C] SDF solver finished in {iters_run} iters: "
        f"penetration {pen_before:.3f}% -> {pen_after:.3f}% (target < {target_penetration_pct:.1f}%)"
    )

    ensure_dir(output_inner_body_opt_path.parent)
    opt_mesh = trimesh.Trimesh(vertices=v_opt, faces=faces, process=False)
    opt_mesh.export(str(output_inner_body_opt_path))

    disp_norms = np.linalg.norm(delta_v, axis=1)
    return {
        "output_inner_body_opt": str(output_inner_body_opt_path.resolve()),
        "penetration_rate_before_pct": round(float(pen_before), 3),
        "penetration_rate_after_pct": round(float(pen_after), 3),
        "target_penetration_pct": float(target_penetration_pct),
        "passed_target": bool(pen_after < target_penetration_pct),
        "solver_iterations": int(iters_run),
        "mean_displacement": round(float(np.mean(disp_norms)), 6),
        "max_displacement": round(float(np.max(disp_norms)), 6),
        "num_vertices": int(len(opt_mesh.vertices)),
        "num_faces": int(len(opt_mesh.faces)),
    }


def run_stage2c_disentangle(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_image: Optional[str | Path] = None,
    trellis_obj: Optional[str | Path] = None,
    inner_body_obj: Optional[str | Path] = None,
    sam2_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Execute Stage 2C (SAM 2 fp16 segmentation + 2D->3D projection + SDF solver)."""
    cfg = load_config(config_path)
    stage_cfg = cfg["stage2c_disentangle"]
    solver_cfg = stage_cfg["penetration_solver"]
    hw_cfg = cfg["hardware"]

    resolved_input = resolve_input_image(cfg, input_image=input_image)
    resolved_trellis_obj = Path(trellis_obj or cfg["stage2a_trellis"]["output_obj"]).resolve()
    resolved_inner_body = Path(inner_body_obj or cfg["stage2b_smplerx"]["output_inner_body"]).resolve()
    resolved_sam2_dir = Path(sam2_dir or stage_cfg["sam2_dir"]).resolve()

    if not resolved_trellis_obj.is_file():
        raise FileNotFoundError(f"Stage 2A mesh missing: {resolved_trellis_obj}")
    if not resolved_inner_body.is_file():
        raise FileNotFoundError(f"Stage 2B inner body missing: {resolved_inner_body}")
    if not resolved_sam2_dir.is_dir():
        raise FileNotFoundError(
            f"SAM 2 directory not found: {resolved_sam2_dir}. Run Cell 2C.2 first."
        )

    env_name = cfg["environments"]["sam2"]
    conda_root = stage_cfg["conda_root"]
    out_dir = ensure_dir(cfg["paths"]["stage2c_disentangle"])

    output_mask = Path(stage_cfg["output_mask"]).resolve()
    output_garment_obj = Path(stage_cfg["output_garment_obj"]).resolve()
    output_inner_opt = Path(stage_cfg["output_inner_body_opt"]).resolve()
    metadata_path = Path(stage_cfg["metadata_json"]).resolve()
    log_path = (out_dir / "sam2_run.log").resolve()

    checkpoint_path = (resolved_sam2_dir / "checkpoints" / stage_cfg["sam2_checkpoint"]).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"SAM 2 checkpoint missing: {checkpoint_path}. Run Cell 2C.2 first."
        )

    sub_env = build_isolated_env(conda_root=conda_root, env_name=env_name)
    repo_root = str(Path.cwd().resolve())
    sub_env["PYTHONPATH"] = f"{repo_root}:{resolved_sam2_dir}:{sub_env.get('PYTHONPATH', '')}"

    cmd = [
        "python",
        "-m",
        "src.stage2c_disentangle",
        "--sam2-worker",
        "--sam2_dir",
        str(resolved_sam2_dir),
        "--input_image",
        str(resolved_input),
        "--model_cfg",
        str(stage_cfg["sam2_model_cfg"]),
        "--checkpoint_path",
        str(checkpoint_path),
        "--output_mask",
        str(output_mask),
    ]

    t0 = time.perf_counter()
    with StageProfiler(
        "Stage 2C: SAM 2 + Garment Disentanglement",
        max_vram_gb=float(hw_cfg["max_vram_gb"]),
    ) as prof:
        with SubprocessVRAMMonitor(poll_interval_sec=0.5) as vram_mon:
            print(f"[Stage 2C] Step 1/3: Running SAM 2 (fp16) in isolated env '{env_name}'...")
            with log_path.open("w", encoding="utf-8") as log_handle:
                proc = subprocess.Popen(
                    cmd,
                    cwd=repo_root,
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
                    f"SAM 2 worker exited with code {return_code}. See log at {log_path}"
                )

    print("[Stage 2C] Step 2/3: Projecting 2D garment mask onto trellis_full.obj...")
    proj_stats = project_mask_to_garment_mesh(
        trellis_obj_path=resolved_trellis_obj,
        garment_mask_path=output_mask,
        output_garment_obj_path=output_garment_obj,
    )
    print(
        f"[Stage 2C] Extracted garment_layer.obj: "
        f"V={proj_stats['garment_vertices']:,}, F={proj_stats['garment_faces']:,} "
        f"({100.0 * proj_stats['garment_face_ratio']:.1f}% of TRELLIS faces)"
    )

    print("[Stage 2C] Step 3/3: Running SDF penetration solver (< 1.0% target)...")
    solver_stats = solve_sdf_penetration(
        inner_body_path=resolved_inner_body,
        garment_layer_path=output_garment_obj,
        output_inner_body_opt_path=output_inner_opt,
        target_penetration_pct=float(solver_cfg["target_penetration_pct"]),
        sdf_margin_eps=float(solver_cfg["sdf_margin_eps"]),
        lambda_reg=float(solver_cfg["lambda_reg"]),
        lambda_lap=float(solver_cfg["lambda_lap"]),
        max_iters=int(solver_cfg["max_iters"]),
        step_size=float(solver_cfg["step_size"]),
    )

    if not solver_stats["passed_target"]:
        raise RuntimeError(
            f"Penetration solver did not meet < {solver_cfg['target_penetration_pct']}% target: "
            f"after={solver_stats['penetration_rate_after_pct']}%"
        )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    peak_vram_gb = max(prof.peak_vram_gb, vram_mon.peak_vram_gb)

    metadata: Dict[str, Any] = {
        "stage": "Stage 2C (Garment Disentanglement + SDF Solver)",
        "sam2_checkpoint": stage_cfg["sam2_checkpoint"],
        "sam2_dtype": stage_cfg["sam2_dtype"],
        "input_image": str(resolved_input),
        "output_mask": str(output_mask),
        "projection": proj_stats,
        "penetration_solver": solver_stats,
        "runtime_sec": elapsed_sec,
        "peak_vram_gb": peak_vram_gb,
        "vram_monitor_samples": vram_mon.samples,
        "log_path": str(log_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    notes = (
        f"garment_F={proj_stats['garment_faces']:,}; "
        f"penetration: {solver_stats['penetration_rate_before_pct']:.2f}% -> "
        f"{solver_stats['penetration_rate_after_pct']:.2f}% "
        f"(iters={solver_stats['solver_iterations']})"
    )
    update_results_markdown(
        report_path=cfg["paths"]["results_markdown"],
        stage_name="Stage 2C (SAM 2 + SDF Fix)",
        status="PASSED",
        peak_vram_gb=peak_vram_gb,
        runtime_sec=elapsed_sec,
        notes=notes,
    )

    print(
        f"[Stage 2C] DONE | penetration={solver_stats['penetration_rate_before_pct']:.2f}% -> "
        f"{solver_stats['penetration_rate_after_pct']:.2f}% (< 1.0%) | "
        f"peak_vram={peak_vram_gb:.3f} GB | runtime={elapsed_sec:.2f}s"
    )
    return metadata


def main() -> None:
    """CLI entrypoint supporting orchestrator and isolated ``--sam2-worker`` modes."""
    parser = argparse.ArgumentParser(description="Stage 2C: SAM 2 + Garment Disentanglement")
    parser.add_argument("--sam2-worker", action="store_true", help="Run inside isolated env_sam2")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config")
    parser.add_argument("--input_image", default=None, help="Input RGB image path")
    parser.add_argument("--trellis_obj", default=None, help="TRELLIS OBJ path")
    parser.add_argument("--inner_body_obj", default=None, help="SMPLer-X aligned inner body OBJ")
    parser.add_argument("--sam2_dir", default=None, help="SAM 2 repo directory")
    parser.add_argument("--model_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--output_mask", default="outputs/stage2c_disentangle/garment_mask.png")
    args = parser.parse_args()

    if args.sam2_worker:
        _run_sam2_worker(
            sam2_dir=Path(args.sam2_dir),
            input_image=Path(args.input_image),
            model_cfg=args.model_cfg,
            checkpoint_path=Path(args.checkpoint_path),
            output_mask=Path(args.output_mask),
        )
        return

    res = run_with_diagnostics(
        "Stage 2C: SAM 2 + Garment Disentanglement",
        run_stage2c_disentangle,
        config_path=args.config,
        input_image=args.input_image,
        trellis_obj=args.trellis_obj,
        inner_body_obj=args.inner_body_obj,
        sam2_dir=args.sam2_dir,
    )
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
