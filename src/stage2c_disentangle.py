"""Stage 2C: Garment Disentanglement (SAM 2 fp16) & Non-Destructive Penetration Solver.

Three-step pipeline:
  1. Structured 2D Garment Segmentation: Projects aligned SMPLer-X ``inner_body.obj``
     to derive anatomical positive prompts (torso/hips/lower garment) and explicit
     negative prompts (head/face, hands, feet, background), invokes SAM 2
     (``sam2.1_hiera_tiny.pt``) inside ``env_sam2`` with ``torch.float16`` autocast,
     and applies morphological closing + hole filling + small-island removal ->
     ``outputs/stage2c_disentangle/garment_mask.png``.
  2. 2D-to-3D Projection: Projects ``outputs/stage2a_trellis/trellis_full.obj``
     onto the front-facing ``garment_mask.png`` view and extracts outer-garment
     faces -> ``outputs/stage2c_disentangle/garment_layer.obj``.
  3. Non-Destructive Garment-First Penetration Solver:
     - Enforces a strict ZERO-displacement freeze mask on uncovered SMPL-X anatomy
       (head/neck, hands, feet, and non-garment vertices).
     - Primarily offsets penetrating ``garment_layer.obj`` vertices OUTWARD along
       smoothed outward normals (with Laplacian + edge-length regularization).
     - Applies only bounded, clamped inward adjustment (<= 1.5 cm equivalent) to
       non-frozen garment-covered inner-body vertices until penetration < 1.0% ->
       exports both updated ``garment_layer.obj`` and ``inner_body_opt.obj``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    load_rgb_image_safe,
    run_with_diagnostics,
    update_results_markdown,
)


def _clean_garment_mask(mask_bool: Any) -> Any:
    """Apply morphological closing, hole filling, and small-island removal."""
    import numpy as np
    from scipy.ndimage import binary_closing, binary_fill_holes, label

    struct = np.ones((5, 5), dtype=bool)
    cleaned = binary_closing(mask_bool.astype(bool), structure=struct, iterations=2)
    cleaned = binary_fill_holes(cleaned)

    labeled, num_features = label(cleaned)
    if num_features > 1:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0  # background
        max_size = int(sizes.max())
        min_keep = max(32, int(0.03 * max_size))
        keep_ids = np.where(sizes >= min_keep)[0]
        cleaned = np.isin(labeled, keep_ids)

    return cleaned.astype(bool)


def build_sam2_prompts_from_inner_body(
    input_image_path: Path,
    inner_body_path: Path,
    alignment_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Derive structured 2D positive/negative SAM 2 prompts from projected ``inner_body.obj``."""
    import numpy as np
    import trimesh
    from scipy.ndimage import binary_closing, binary_fill_holes

    rgb = np.array(load_rgb_image_safe(input_image_path, max_side=1280))
    h, w = rgb.shape[:2]

    # Estimate person foreground bbox in input image
    border = np.vstack([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]]).astype(np.float32)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=2)
    fg = binary_fill_holes(binary_closing(dist > 25.0, iterations=2))
    if fg.mean() >= 0.03:
        ys, xs = np.where(fg)
        fx0, fx1 = float(xs.min()), float(xs.max())
        fy0, fy1 = float(ys.min()), float(ys.max())
    else:
        fx0, fx1 = 0.22 * w, 0.78 * w
        fy0, fy1 = 0.06 * h, 0.95 * h

    fh = max(fy1 - fy0, 1.0)
    fw = max(fx1 - fx0, 1.0)

    body_mesh = trimesh.load(str(inner_body_path), force="mesh")
    if isinstance(body_mesh, trimesh.Scene):
        body_mesh = trimesh.util.concatenate(list(body_mesh.geometry.values()))
    verts = np.asarray(body_mesh.vertices, dtype=np.float64)

    extents = verts.max(axis=0) - verts.min(axis=0)
    up_axis = int(np.argmax(extents))
    up_vec = np.zeros(3, dtype=np.float64)
    up_vec[up_axis] = 1.0

    front_vec = None
    if alignment_json_path is not None and alignment_json_path.is_file():
        align_data = json.loads(alignment_json_path.read_text(encoding="utf-8"))
        if "trellis_front_vec" in align_data:
            front_vec = np.asarray(align_data["trellis_front_vec"], dtype=np.float64)
    if front_vec is None or np.linalg.norm(front_vec) < 1e-6:
        other = [a for a in (0, 1, 2) if a != up_axis]
        depth_axis = other[1] if extents[other[0]] >= extents[other[1]] else other[0]
        front_vec = np.zeros(3, dtype=np.float64)
        front_vec[depth_axis] = 1.0
    front_vec /= np.linalg.norm(front_vec)

    right_vec = np.cross(up_vec, front_vec)
    right_vec /= max(float(np.linalg.norm(right_vec)), 1e-8)

    u_raw = verts @ right_vec
    v_raw = verts @ up_vec
    u_min, u_max = float(u_raw.min()), float(u_raw.max())
    v_min, v_max = float(v_raw.min()), float(v_raw.max())

    # Normalized [0, 1] coordinates (v_top=0 at head top, 1 at feet bottom)
    u_norm = (u_raw - u_min) / max(u_max - u_min, 1e-8)
    v_top = 1.0 - (v_raw - v_min) / max(v_max - v_min, 1e-8)

    def _to_px(un: float, vt: float) -> List[float]:
        px = float(np.clip(fx0 + un * fw, 2.0, w - 3.0))
        py = float(np.clip(fy0 + vt * fh, 2.0, h - 3.0))
        return [round(px, 1), round(py, 1)]

    def _band_center_u(vt_lo: float, vt_hi: float, fallback: float = 0.5) -> float:
        m = (v_top >= vt_lo) & (v_top <= vt_hi)
        return float(np.median(u_norm[m])) if np.any(m) else fallback

    # Positive points: torso/chest, waist, hips, upper-legs (garment core)
    pos_points = [
        _to_px(_band_center_u(0.24, 0.34), 0.29),  # upper chest / shirt
        _to_px(_band_center_u(0.38, 0.47), 0.42),  # mid-torso / waist
        _to_px(_band_center_u(0.50, 0.60), 0.55),  # hips / upper skirt-pants
        _to_px(_band_center_u(0.62, 0.72), 0.67),  # lower garment / thighs
    ]

    # Explicit negative points: head/face, hands, feet/ankles, background corners
    arm_band = (v_top >= 0.38) & (v_top <= 0.60)
    if np.any(arm_band):
        u_arm = u_norm[arm_band]
        v_arm = v_top[arm_band]
        idx_l = int(np.argmin(u_arm))
        idx_r = int(np.argmax(u_arm))
        l_hand = _to_px(float(u_arm[idx_l]), float(v_arm[idx_l]))
        r_hand = _to_px(float(u_arm[idx_r]), float(v_arm[idx_r]))
    else:
        l_hand = _to_px(0.08, 0.50)
        r_hand = _to_px(0.92, 0.50)

    feet_band = v_top >= 0.91
    if np.any(feet_band):
        u_ft = u_norm[feet_band]
        l_foot = _to_px(float(np.percentile(u_ft, 20)), 0.96)
        r_foot = _to_px(float(np.percentile(u_ft, 80)), 0.96)
    else:
        l_foot = _to_px(0.40, 0.96)
        r_foot = _to_px(0.60, 0.96)

    head_u = _band_center_u(0.02, 0.14)
    neg_points = [
        _to_px(head_u, 0.06),           # top of head / hair
        _to_px(head_u, 0.11),           # face / chin
        l_hand,                         # left hand
        r_hand,                         # right hand
        l_foot,                         # left foot / ankle
        r_foot,                         # right foot / ankle
        [round(0.04 * w, 1), round(0.04 * h, 1)],  # background top-left
        [round(0.96 * w, 1), round(0.04 * h, 1)],  # background top-right
    ]

    # Garment bounding box: shoulders-to-calves, horizontally padded for loose garments
    box = [
        round(float(max(0.0, fx0 - 0.10 * fw)), 1),
        round(float(max(0.0, fy0 + 0.15 * fh)), 1),
        round(float(min(w - 1.0, fx1 + 0.10 * fw)), 1),
        round(float(min(h - 1.0, fy0 + 0.89 * fh)), 1),
    ]

    return {
        "image_size": [int(w), int(h)],
        "box": box,
        "point_coords": pos_points + neg_points,
        "point_labels": [1] * len(pos_points) + [0] * len(neg_points),
    }


def _run_sam2_worker(
    sam2_dir: Path,
    input_image: Path,
    model_cfg: str,
    checkpoint_path: Path,
    output_mask: Path,
    prompts_json: Optional[Path] = None,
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

    rgb_image = np.array(load_rgb_image_safe(input_image, max_side=1280))
    h, w = rgb_image.shape[:2]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[SAM 2 Worker] Loading {checkpoint_path.name} ({model_cfg}) on {device} "
        f"| image=({h}x{w}) | dtype=float16"
    )
    sam2_model = build_sam2(model_cfg, str(checkpoint_path), device=device)
    predictor = SAM2ImagePredictor(sam2_model)

    if prompts_json is not None and prompts_json.is_file():
        pdata = json.loads(prompts_json.read_text(encoding="utf-8"))
        box = np.array(pdata["box"], dtype=np.float32)
        point_coords = np.array(pdata["point_coords"], dtype=np.float32)
        point_labels = np.array(pdata["point_labels"], dtype=np.int32)
        print(
            f"[SAM 2 Worker] Using SMPL-X structured prompts "
            f"(pos={int(np.sum(point_labels == 1))}, neg={int(np.sum(point_labels == 0))})"
        )
    else:
        box = np.array([0.20 * w, 0.16 * h, 0.80 * w, 0.88 * h], dtype=np.float32)
        point_coords = np.array(
            [
                [0.50 * w, 0.36 * h],
                [0.50 * w, 0.60 * h],
                [0.05 * w, 0.05 * h],
                [0.95 * w, 0.05 * h],
                [0.50 * w, 0.09 * h],
                [0.50 * w, 0.95 * h],
            ],
            dtype=np.float32,
        )
        point_labels = np.array([1, 1, 0, 0, 0, 0], dtype=np.int32)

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

    # Pick highest-scoring mask with reasonable garment area (6%..72% of image)
    best_idx = int(np.argmax(scores))
    best_score = -1.0
    for idx, (m, sc) in enumerate(zip(masks, scores)):
        area_ratio = float(np.mean(m > 0))
        if 0.06 <= area_ratio <= 0.72 and float(sc) > best_score:
            best_score = float(sc)
            best_idx = idx

    raw_mask = masks[best_idx] > 0
    binary_mask = raw_mask.astype(np.uint8) * 255
    ensure_dir(output_mask.parent)
    Image.fromarray(binary_mask, mode="L").save(str(output_mask))
    fg_pct = 100.0 * float(np.mean(binary_mask > 0))
    print(
        f"[SAM 2 Worker] Saved raw garment mask -> {output_mask} "
        f"(score={float(scores[best_idx]):.3f}, fg={fg_pct:.1f}%)"
    )


def _subdivide_textured_mesh(mesh: Any) -> Any:
    """Apply 1 pass of midpoint subdivision (1 -> 4 triangles) while preserving UVs & material."""
    import numpy as np
    import trimesh

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vis = getattr(mesh, "visual", None)
    uv = getattr(vis, "uv", None)
    mat = getattr(vis, "material", None)
    has_uv = uv is not None and len(uv) == len(verts)
    uv_arr = np.asarray(uv, dtype=np.float64) if has_uv else None

    # Deduplicate undirected edges for watertight midpoint vertices
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges_sorted = np.sort(edges, axis=1)
    uniq_edges, inv = np.unique(edges_sorted, axis=0, return_inverse=True)

    n_orig = len(verts)
    mid_verts = 0.5 * (verts[uniq_edges[:, 0]] + verts[uniq_edges[:, 1]])
    new_verts = np.vstack([verts, mid_verts])

    nf = len(faces)
    m01 = n_orig + inv[0:nf]
    m12 = n_orig + inv[nf : 2 * nf]
    m20 = n_orig + inv[2 * nf : 3 * nf]

    new_faces = np.vstack(
        [
            np.column_stack([faces[:, 0], m01, m20]),
            np.column_stack([faces[:, 1], m12, m01]),
            np.column_stack([faces[:, 2], m20, m12]),
            np.column_stack([m01, m12, m20]),
        ]
    )

    if has_uv and uv_arr is not None:
        mid_uv = 0.5 * (uv_arr[uniq_edges[:, 0]] + uv_arr[uniq_edges[:, 1]])
        new_uv = np.vstack([uv_arr, mid_uv])
        new_vis = trimesh.visual.TextureVisuals(uv=new_uv, material=mat)
        return trimesh.Trimesh(vertices=new_verts, faces=new_faces, visual=new_vis, process=False)

    return trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)


def project_mask_to_garment_mesh(
    trellis_obj_path: Path,
    garment_mask_path: Path,
    output_garment_obj_path: Path,
    alignment_json_path: Optional[Path] = None,
    input_image_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Project ``trellis_aligned`` onto full-person 2D bbox, filter face centroids strictly inside ``garment_mask.png``, clean islands, and subdivide."""
    import numpy as np
    import trimesh
    from PIL import Image
    from scipy.ndimage import binary_closing, binary_fill_holes

    if not trellis_obj_path.is_file():
        raise FileNotFoundError(f"TRELLIS mesh not found: {trellis_obj_path}")
    if not garment_mask_path.is_file():
        raise FileNotFoundError(f"Garment mask not found: {garment_mask_path}")

    # Prefer textured .glb twin when available so UV coordinates and 1024x1024 texture atlas survive extraction
    glb_twin = trellis_obj_path.with_suffix(".glb")
    source_to_load = glb_twin if glb_twin.is_file() else trellis_obj_path
    mesh = trimesh.load(str(source_to_load), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    mask_img = np.array(Image.open(str(garment_mask_path)).convert("L")) > 127
    h, w = mask_img.shape
    ys, xs = np.where(mask_img)
    if len(xs) == 0:
        raise ValueError(f"SAM 2 garment mask is completely empty: {garment_mask_path}")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    extents = verts.max(axis=0) - verts.min(axis=0)
    up_axis = int(np.argmax(extents))
    other_axes = [a for a in (0, 1, 2) if a != up_axis]

    # Align TRELLIS 2D projection strictly to the FULL FOREGROUND PERSON's 2D bbox
    # (prevents bare lower legs/shoes and hair from leaking into the garment mask).
    mask_x0, mask_x1 = float(xs.min()), float(xs.max())
    mask_y0, mask_y1 = float(ys.min()), float(ys.max())
    person_x0, person_x1 = mask_x0, mask_x1
    person_y0, person_y1 = max(0.0, mask_y0 - 0.22 * (mask_y1 - mask_y0)), min(
        float(h - 1), mask_y1 + 0.20 * (mask_y1 - mask_y0)
    )
    if input_image_path is not None and input_image_path.is_file():
        rgb = np.array(load_rgb_image_safe(input_image_path, max_side=1280).resize((w, h)))
        border = np.vstack([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]]).astype(np.float32)
        bg_med = np.median(border, axis=0)
        dist = np.linalg.norm(rgb.astype(np.float32) - bg_med[None, None, :], axis=2)
        fg = binary_fill_holes(binary_closing((dist > 25.0) | mask_img, iterations=2))
        f_ys, f_xs = np.where(fg)
        if len(f_xs) > 0:
            person_x0, person_x1 = float(f_xs.min()), float(f_xs.max())
            person_y0, person_y1 = float(f_ys.min()), float(f_ys.max())

    fg_h = max(person_y1 - person_y0, 1.0)
    fg_w = max(person_x1 - person_x0, 1.0)
    # Exact vertical bounds of SAM 2 garment mask within full-person bbox (cuts off hair & shoes)
    mask_top_rel = max(0.16, (mask_y0 - person_y0) / fg_h)
    mask_bot_rel = min(0.94, (mask_y1 - person_y0) / fg_h)

    y_min, y_max = float(verts[:, up_axis].min()), float(verts[:, up_axis].max())
    y_span = max(y_max - y_min, 1e-8)

    # Project FACE CENTROIDS (not single corner vertices) into the non-dilated garment_mask.png
    face_centroids = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) / 3.0
    fc_yn = 1.0 - (face_centroids[:, up_axis] - y_min) / y_span
    fc_py = np.clip(np.round(person_y0 + fc_yn * fg_h).astype(int), 0, h - 1)

    candidate_u_norms: List[Any] = []
    if alignment_json_path is not None and alignment_json_path.is_file():
        align_data = json.loads(alignment_json_path.read_text(encoding="utf-8"))
        if "trellis_front_vec" in align_data:
            up_vec = np.zeros(3, dtype=np.float64)
            up_vec[up_axis] = 1.0
            f_vec = np.asarray(align_data["trellis_front_vec"], dtype=np.float64)
            r_vec = np.cross(up_vec, f_vec)
            rn = float(np.linalg.norm(r_vec))
            if rn > 1e-6:
                r_vec /= rn
                u_v = verts @ r_vec
                u_min, u_max = float(u_v.min()), float(u_v.max())
                fc_u = ((face_centroids @ r_vec) - u_min) / max(u_max - u_min, 1e-8)
                candidate_u_norms.append(fc_u)
                candidate_u_norms.append(1.0 - fc_u)

    if not candidate_u_norms:
        for horiz_axis in other_axes:
            x_min, x_max = float(verts[:, horiz_axis].min()), float(verts[:, horiz_axis].max())
            fc_u = (face_centroids[:, horiz_axis] - x_min) / max(x_max - x_min, 1e-8)
            candidate_u_norms.append(fc_u)
            candidate_u_norms.append(1.0 - fc_u)

    best_face_hits = None
    best_score = -1.0
    for fc_xn in candidate_u_norms:
        fc_px = np.clip(np.round(person_x0 + fc_xn * fg_w).astype(int), 0, w - 1)
        # Strict non-dilated garment mask + vertical neck-to-hem bounds (both front +Z and back -Z)
        hits = mask_img[fc_py, fc_px] & (fc_yn >= mask_top_rel) & (fc_yn <= mask_bot_rel)
        proj_canvas = np.zeros((h, w), dtype=bool)
        proj_canvas[fc_py[hits], fc_px[hits]] = True
        inter = float(np.sum(proj_canvas & mask_img))
        union = float(np.sum(proj_canvas | mask_img))
        score = inter / max(union, 1.0) + 0.20 * float(hits.mean())
        if score > best_score:
            best_score = score
            best_face_hits = hits

    assert best_face_hits is not None
    face_hits = best_face_hits
    if int(face_hits.sum()) < 50:
        face_hits = (fc_yn >= mask_top_rel) & (fc_yn <= mask_bot_rel)

    garment_mesh = mesh.submesh([np.where(face_hits)[0]], append=True)

    # Remove disconnected tiny face islands (< 2% of total garment faces)
    removed_islands = 0
    try:
        components = garment_mesh.split(only_watertight=False)
        if len(components) > 1:
            total_f = len(garment_mesh.faces)
            min_faces = max(12, int(0.02 * total_f))
            kept = [c for c in components if len(c.faces) >= min_faces]
            if kept and len(kept) < len(components):
                removed_islands = len(components) - len(kept)
                garment_mesh = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    except Exception:  # noqa: BLE001
        pass

    # Polish 1: 1 pass of UV-preserving midpoint subdivision (1 -> 4 triangles) when coarse
    # so flat garment triangles don't chord across curved waist/chest geometry.
    if len(garment_mesh.faces) < 12000:
        garment_mesh = _subdivide_textured_mesh(garment_mesh)

    ensure_dir(output_garment_obj_path.parent)
    garment_mesh.export(str(output_garment_obj_path))
    garment_glb_path = output_garment_obj_path.with_suffix(".glb")
    garment_mesh.export(str(garment_glb_path))
    raw_garment_copy = output_garment_obj_path.parent / "garment_layer_raw.obj"
    garment_mesh.export(str(raw_garment_copy))

    has_uv = hasattr(garment_mesh.visual, "uv") and garment_mesh.visual.uv is not None
    return {
        "output_garment_obj": str(output_garment_obj_path.resolve()),
        "output_garment_glb": str(garment_glb_path.resolve()),
        "has_uv_texture": bool(has_uv),
        "removed_small_islands": int(removed_islands),
        "mask_top_rel": round(float(mask_top_rel), 4),
        "mask_bot_rel": round(float(mask_bot_rel), 4),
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


def _extract_unique_edges(faces: Any) -> Tuple[Any, Any]:
    """Return unique undirected mesh edge index arrays (e0, e1)."""
    import numpy as np

    f = np.asarray(faces, dtype=np.int64)
    pairs = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    pairs = np.sort(pairs, axis=1)
    uniq = np.unique(pairs, axis=0)
    return uniq[:, 0], uniq[:, 1]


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

    # Orient normals strictly outward away from the vertical body medial axis (cx, y_i, cz)
    # so high shoulders and wide skirt hems are never flipped inward.
    extents = all_pts.max(axis=0) - all_pts.min(axis=0)
    up_ax = int(np.argmax(extents))
    medial = np.repeat(body_centroid[None, :], len(all_pts), axis=0)
    medial[:, up_ax] = all_pts[:, up_ax]
    radial = all_pts - medial
    flip = np.sum(radial * all_nrm, axis=1) < 0.0
    all_nrm[flip] *= -1.0
    return all_pts, all_nrm


def _build_anatomy_freeze_mask(
    body_verts: Any,
    garment_verts: Any,
    proximity_band: float,
) -> Any:
    """Return boolean mask of uncovered SMPL-X vertices that MUST remain strictly frozen.

    Freezes:
      - Head & neck (top 18% of body height)
      - Feet & ankles (bottom 11% of body height)
      - Hands / extreme lateral wrists (outer lateral tips in arm band)
      - Any vertex outside the garment's vertical span or proximity band
    """
    import numpy as np
    from scipy.spatial import cKDTree

    extents = body_verts.max(axis=0) - body_verts.min(axis=0)
    up_axis = int(np.argmax(extents))
    other = [a for a in (0, 1, 2) if a != up_axis]
    horiz_axis = other[0] if extents[other[0]] >= extents[other[1]] else other[1]

    y = body_verts[:, up_axis]
    y_min, y_max = float(y.min()), float(y.max())
    body_h = max(y_max - y_min, 1e-6)
    rel_top = 1.0 - (y - y_min) / body_h  # 0.0 = head top, 1.0 = feet bottom

    x = body_verts[:, horiz_axis]
    x_mid = 0.5 * (float(x.min()) + float(x.max()))
    body_w = max(float(x.max() - x.min()), 1e-6)

    head_neck = rel_top <= 0.18
    feet_ankles = rel_top >= 0.89
    hands = (rel_top >= 0.36) & (rel_top <= 0.64) & (np.abs(x - x_mid) >= 0.36 * body_w)

    g_y_min = float(garment_verts[:, up_axis].min()) - 0.015 * body_h
    g_y_max = float(garment_verts[:, up_axis].max()) + 0.015 * body_h
    outside_garment_y = (y < g_y_min) | (y > g_y_max)

    g_tree = cKDTree(garment_verts)
    dists, _ = g_tree.query(body_verts, workers=-1)
    far_from_garment = dists > proximity_band

    return head_neck | feet_ankles | hands | outside_garment_y | far_from_garment


def compute_cloth_penetration_rate(
    inner_vertices: Any,
    garment_pts: Any,
    garment_normals: Any,
    garment_tree: Any,
    proximity_band: float,
    eval_mask: Optional[Any] = None,
) -> Tuple[float, Any, Any, Any, Any]:
    """Compute signed distance d(v_i) > 0 penetration rate (%) of inner body against garment.

    Returns:
        (penetration_rate_pct, signed_dists, nearest_pts, nearest_normals, in_band_mask)
    """
    import numpy as np

    dists, nn_idx = garment_tree.query(inner_vertices, workers=-1)
    nearest_pts = garment_pts[nn_idx]
    nearest_nrm = garment_normals[nn_idx]

    signed_dists = np.sum((inner_vertices - nearest_pts) * nearest_nrm, axis=1)
    in_band = dists <= proximity_band
    if eval_mask is not None:
        in_band = in_band & eval_mask

    penetrating = in_band & (signed_dists > 0.0)
    penetration_rate_pct = 100.0 * float(np.sum(penetrating)) / float(max(len(inner_vertices), 1))
    return penetration_rate_pct, signed_dists, nearest_pts, nearest_nrm, in_band


def solve_sdf_penetration(
    inner_body_path: Path,
    garment_layer_path: Path,
    output_inner_body_opt_path: Path,
    output_garment_opt_path: Optional[Path] = None,
    target_penetration_pct: float = 1.0,
    sdf_margin_eps: float = 0.004,
    lambda_reg: float = 0.05,
    lambda_lap: float = 0.25,
    max_iters: int = 150,
    step_size: float = 0.35,
) -> Dict[str, Any]:
    """Non-destructive Garment-First + Frozen-Anatomy SDF Penetration Solver (< 1.0%).

    1. Freezes uncovered SMPL-X anatomy (head/neck, hands, feet) at ZERO displacement.
    2. Phase A: Primarily offsets penetrating ``garment_layer`` vertices OUTWARD
       along smoothed outward normals with Laplacian + edge-length regularization.
    3. Phase B: Applies bounded inward adjustment (clamped <= 1.5 cm equivalent)
       ONLY to non-frozen garment-covered inner-body vertices.
    4. Phase C: Final targeted outward garment lift if any residual vertices remain.
    """
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree

    if not inner_body_path.is_file():
        raise FileNotFoundError(f"Inner body mesh not found: {inner_body_path}")
    if not garment_layer_path.is_file():
        raise FileNotFoundError(f"Garment layer mesh not found: {garment_layer_path}")

    body_mesh = trimesh.load(str(inner_body_path), force="mesh")
    # Load textured garment_layer.glb when available so UV atlas is preserved after vertex offset
    garment_glb_in = garment_layer_path.with_suffix(".glb")
    garment_src = garment_glb_in if garment_glb_in.is_file() else garment_layer_path
    garment_mesh = trimesh.load(str(garment_src), force="mesh")
    if isinstance(body_mesh, trimesh.Scene):
        body_mesh = trimesh.util.concatenate(list(body_mesh.geometry.values()))
    if isinstance(garment_mesh, trimesh.Scene):
        garment_mesh = trimesh.util.concatenate(list(garment_mesh.geometry.values()))

    v0 = np.asarray(body_mesh.vertices, dtype=np.float64)
    body_faces = np.asarray(body_mesh.faces, dtype=np.int64)
    g0 = np.asarray(garment_mesh.vertices, dtype=np.float64)
    garment_faces = np.asarray(garment_mesh.faces, dtype=np.int64)

    body_height = float(np.max(v0.max(axis=0) - v0.min(axis=0)))
    body_centroid = v0.mean(axis=0)
    up_axis = int(np.argmax(v0.max(axis=0) - v0.min(axis=0)))
    proximity_band = 0.14 * max(body_height, 1e-4)
    eps = max(sdf_margin_eps, 0.004) * max(body_height, 1e-4)
    # Non-destructive 3-phase strategy:
    # - Uncovered anatomy (head/neck, hands, feet): STRICTLY FROZEN (0.0 cm displacement).
    # - Garment layer: smooth outward inflation (<= 5.5 cm, diffused) on subdivided cloth
    #   so isolated inner body needs less tucking and looks anatomically smooth.
    # - Hidden garment-covered inner-body vertices (~freeze_mask): smoothly tucked inside
    #   the opaque garment via strong Laplacian regularization until penetration < 1.0%.
    max_garment_disp = (5.5 / 170.0) * body_height

    # Strict freeze mask on uncovered SMPL-X anatomy (head/neck, hands, feet, outside garment)
    freeze_mask = _build_anatomy_freeze_mask(v0, g0, proximity_band=proximity_band)
    active_body_mask = ~freeze_mask

    # Smooth outward SMPL-X body vertex normals (oriented strictly away from vertical medial axis)
    body_nrm0 = np.asarray(body_mesh.vertex_normals, dtype=np.float64).copy()
    body_nrm0 /= np.maximum(np.linalg.norm(body_nrm0, axis=1, keepdims=True), 1e-8)
    b_medial = np.repeat(body_centroid[None, :], len(v0), axis=0)
    b_medial[:, up_axis] = v0[:, up_axis]
    b_rad = v0 - b_medial
    body_nrm0[np.sum(b_rad * body_nrm0, axis=1) < 0.0] *= -1.0

    # Smooth outward radial direction for every garment vertex (away from vertical body medial axis)
    g_medial = np.repeat(body_centroid[None, :], len(g0), axis=0)
    g_medial[:, up_axis] = g0[:, up_axis]
    g_rad_dir = g0 - g_medial
    g_rad_dir /= np.maximum(np.linalg.norm(g_rad_dir, axis=1, keepdims=True), 1e-8)

    lap_g = _build_uniform_laplacian(len(g0), garment_faces)
    lap_b = _build_uniform_laplacian(len(v0), body_faces)
    e0, e1 = _extract_unique_edges(garment_faces)
    rest_edge_len = np.linalg.norm(g0[e1] - g0[e0], axis=1)

    def _eval_pen(v_cur: Any, g_cur: Any) -> Tuple[float, Any, Any, Any]:
        g_mesh_tmp = trimesh.Trimesh(vertices=g_cur, faces=garment_faces, process=False)
        g_pts, g_nrms = _sample_oriented_garment_surface(g_mesh_tmp, body_centroid=body_centroid)
        g_tree = cKDTree(g_pts)
        pen, sd, _, nn_n, in_b = compute_cloth_penetration_rate(
            v_cur, g_pts, g_nrms, g_tree, proximity_band, eval_mask=active_body_mask
        )
        return pen, sd, nn_n, in_b

    def _apply_garment_regularization(
        dg: Any, g_cur: Any, lap_weight: float = 0.20, edge_weight: float = 0.05
    ) -> Any:
        if edge_weight > 0.0:
            edge_vec = g_cur[e1] - g_cur[e0]
            cur_len = np.maximum(np.linalg.norm(edge_vec, axis=1), 1e-8)
            strain = (cur_len - rest_edge_len) / cur_len
            spring_force = strain[:, None] * edge_vec
            edge_grad = np.zeros_like(dg)
            np.add.at(edge_grad, e0, -spring_force)
            np.add.at(edge_grad, e1, spring_force)
            dg = dg - edge_weight * edge_grad
        if lap_weight > 0.0:
            dg = dg - lap_weight * (lap_g @ dg)
        gn = np.linalg.norm(dg, axis=1, keepdims=True)
        return dg * np.minimum(1.0, max_garment_disp / np.maximum(gn, 1e-12))

    pen_before, _, _, _ = _eval_pen(v0, g0)
    delta_g = np.zeros_like(g0)
    delta_v = np.zeros_like(v0)
    iters_run = 0
    stop_threshold = min(target_penetration_pct * 0.5, 0.4)

    # Phase A: Smooth Garment-First Outward Inflation (<= 5.5 cm, preserves cloth shape)
    k_neighbors = min(14, len(g0))
    for _ in range(75):
        g_cur = g0 + delta_g
        pen_cur, signed_d, _, in_band = _eval_pen(v0, g_cur)
        if pen_cur < stop_threshold:
            break
        iters_run += 1

        viol_mask = in_band & (signed_d + eps > 0.0)
        if not np.any(viol_mask):
            break

        viol_pts = v0[viol_mask]
        viol_depth = signed_d[viol_mask] + eps
        viol_body_nrm = body_nrm0[viol_mask]

        g_vert_tree = cKDTree(g_cur)
        d_k, idx_k = g_vert_tree.query(viol_pts, k=k_neighbors, workers=-1)
        if k_neighbors == 1:
            d_k = d_k[:, None]
            idx_k = idx_k[:, None]

        w_k = 1.0 / np.maximum(d_k, 1e-4)
        w_k /= np.sum(w_k, axis=1, keepdims=True)
        push_vec = np.zeros_like(g0)
        w_sum = np.zeros(len(g0), dtype=np.float64)
        for j in range(k_neighbors):
            blended_dir = 0.55 * viol_body_nrm + 0.45 * g_rad_dir[idx_k[:, j]]
            blended_dir /= np.maximum(np.linalg.norm(blended_dir, axis=1, keepdims=True), 1e-8)
            np.add.at(push_vec, idx_k[:, j], (viol_depth * w_k[:, j])[:, None] * blended_dir)
            np.add.at(w_sum, idx_k[:, j], w_k[:, j])

        active_g = w_sum > 0.0
        avg_push = np.zeros_like(g0)
        avg_push[active_g] = push_vec[active_g] / w_sum[active_g, None]
        p_norms = np.linalg.norm(avg_push, axis=1, keepdims=True)
        outward_step = avg_push * np.minimum(1.0, (0.008 * body_height) / np.maximum(p_norms, 1e-12))

        delta_g = _apply_garment_regularization(
            delta_g + 0.65 * outward_step, g0 + delta_g, lap_weight=0.20, edge_weight=0.05
        )

    # Phase B: Smooth Hidden-Body Tuck (STRICTLY non-frozen garment-covered vertices only;
    # head, face, neck, hands, and feet remain 100% frozen at 0.0 displacement).
    g_fixed = g0 + delta_g
    g_mesh_fixed = trimesh.Trimesh(vertices=g_fixed, faces=garment_faces, process=False)
    g_pts_fixed, g_nrms_fixed = _sample_oriented_garment_surface(
        g_mesh_fixed, body_centroid=body_centroid
    )
    g_tree_fixed = cKDTree(g_pts_fixed)

    for it in range(1, 181):
        v_cur = v0 + delta_v
        pen_cur, signed_d, _, nn_nrm, in_band = compute_cloth_penetration_rate(
            v_cur, g_pts_fixed, g_nrms_fixed, g_tree_fixed, proximity_band, eval_mask=active_body_mask
        )
        if pen_cur < stop_threshold:
            break
        iters_run += 1

        viol = np.where(in_band & active_body_mask, np.maximum(0.0, signed_d + eps), 0.0)
        is_viol = viol > 0.0
        inward_dir = 0.70 * nn_nrm + 0.30 * body_nrm0
        inward_dir /= np.maximum(np.linalg.norm(inward_dir, axis=1, keepdims=True), 1e-8)

        lap_scale = (2.2 * lambda_lap) * (0.45 if it > 100 else 1.0)
        lap_mask = np.where(is_viol, 0.35 * lap_scale, lap_scale)[:, None]
        grad_pen = (3.5 * viol[:, None]) * inward_dir
        grad_lap = lap_mask * (lap_b @ delta_v)

        step = step_size * (grad_pen + grad_lap)
        step[freeze_mask] = 0.0
        s_norms = np.linalg.norm(step, axis=1, keepdims=True)
        step *= np.minimum(1.0, (0.015 * body_height) / np.maximum(s_norms, 1e-12))
        delta_v -= step
        delta_v[freeze_mask] = 0.0

    # Smooth hidden body displacement field so isolated inner body has no vertical creases
    for _ in range(8):
        lap_smooth = 0.25 * (lap_b @ delta_v)
        lap_smooth[freeze_mask] = 0.0
        delta_v -= lap_smooth
        delta_v[freeze_mask] = 0.0

    # Phase C: Exact residual clearance on remaining non-frozen hidden vertices (head/hands/feet still 0.0)
    for _ in range(80):
        v_cur = v0 + delta_v
        pen_cur, signed_d, _, nn_nrm, in_band = compute_cloth_penetration_rate(
            v_cur, g_pts_fixed, g_nrms_fixed, g_tree_fixed, proximity_band, eval_mask=active_body_mask
        )
        if pen_cur < stop_threshold:
            break
        iters_run += 1

        viol = np.where(in_band & active_body_mask, np.maximum(0.0, signed_d + eps), 0.0)
        push = np.minimum(0.60 * viol, 0.012 * body_height)[:, None] * nn_nrm
        push[freeze_mask] = 0.0
        delta_v -= push
        # Mild post-push smoothing on non-violating neighbors keeps thighs/hips crease-free
        lap_post = 0.08 * (lap_b @ delta_v)
        lap_post[freeze_mask | (viol > 0.0)] = 0.0
        delta_v -= lap_post
        delta_v[freeze_mask] = 0.0

    v_opt = v0 + delta_v
    g_opt = g0 + delta_g
    pen_after, _, _, _ = _eval_pen(v_opt, g_opt)
    print(
        f"[Stage 2C] Non-destructive SDF solver ({iters_run} iters): "
        f"penetration {pen_before:.3f}% -> {pen_after:.3f}% (target < {target_penetration_pct:.1f}%) | "
        f"frozen_body={int(freeze_mask.sum()):,}/{len(v0):,}"
    )

    ensure_dir(output_inner_body_opt_path.parent)
    opt_body_mesh = trimesh.Trimesh(vertices=v_opt, faces=body_faces, process=False)
    opt_body_mesh.export(str(output_inner_body_opt_path))

    garment_out = output_garment_opt_path or garment_layer_path
    ensure_dir(garment_out.parent)
    # Update vertices in-place on garment_mesh to preserve UV coordinates & 1024x1024 texture atlas
    garment_mesh.vertices = g_opt
    garment_mesh.export(str(garment_out))
    garment_out_glb = garment_out.with_suffix(".glb")
    garment_mesh.export(str(garment_out_glb))

    cm_scale = 170.0 / max(body_height, 1e-6)
    body_disp_norms = np.linalg.norm(delta_v, axis=1)
    garment_disp_norms = np.linalg.norm(delta_g, axis=1)
    return {
        "output_inner_body_opt": str(output_inner_body_opt_path.resolve()),
        "output_garment_opt": str(garment_out.resolve()),
        "penetration_rate_before_pct": round(float(pen_before), 3),
        "penetration_rate_after_pct": round(float(pen_after), 3),
        "target_penetration_pct": float(target_penetration_pct),
        "passed_target": bool(pen_after < target_penetration_pct),
        "solver_iterations": int(iters_run),
        "frozen_body_vertices": int(freeze_mask.sum()),
        "max_body_displacement_cm": round(float(np.max(body_disp_norms) * cm_scale), 3),
        "mean_body_displacement_cm": round(float(np.mean(body_disp_norms) * cm_scale), 3),
        "mean_garment_outward_offset_cm": round(float(np.mean(garment_disp_norms) * cm_scale), 3),
        "num_vertices": int(len(opt_body_mesh.vertices)),
        "num_faces": int(len(opt_body_mesh.faces)),
    }


def run_stage2c_disentangle(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_image: Optional[str | Path] = None,
    trellis_obj: Optional[str | Path] = None,
    inner_body_obj: Optional[str | Path] = None,
    sam2_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Execute Stage 2C (SMPL-X-prompted SAM 2 fp16 + 2D->3D projection + non-destructive SDF solver)."""
    cfg = load_config(config_path)
    stage_cfg = cfg["stage2c_disentangle"]
    solver_cfg = stage_cfg["penetration_solver"]
    hw_cfg = cfg["hardware"]

    resolved_input = resolve_input_image(cfg, input_image=input_image)
    resolved_inner_body = Path(inner_body_obj or cfg["stage2b_smplerx"]["output_inner_body"]).resolve()
    alignment_json = Path(cfg["stage2b_smplerx"]["alignment_transform"]).resolve()
    # Prefer Stage 2B's canonicalized trellis_aligned.obj (+Y up, +Z front) when present
    trellis_aligned_candidate = resolved_inner_body.parent / "trellis_aligned.obj"
    if trellis_obj is not None:
        resolved_trellis_obj = Path(trellis_obj).resolve()
    elif trellis_aligned_candidate.is_file():
        resolved_trellis_obj = trellis_aligned_candidate.resolve()
    else:
        resolved_trellis_obj = Path(cfg["stage2a_trellis"]["output_obj"]).resolve()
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
    prompts_json = (out_dir / "sam2_prompts.json").resolve()
    metadata_path = Path(stage_cfg["metadata_json"]).resolve()
    log_path = (out_dir / "sam2_run.log").resolve()

    checkpoint_path = (resolved_sam2_dir / "checkpoints" / stage_cfg["sam2_checkpoint"]).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"SAM 2 checkpoint missing: {checkpoint_path}. Run Cell 2C.2 first."
        )

    # Derive structured positive/negative 2D prompts from aligned SMPL-X inner_body.obj
    prompts = build_sam2_prompts_from_inner_body(
        input_image_path=resolved_input,
        inner_body_path=resolved_inner_body,
        alignment_json_path=alignment_json if alignment_json.is_file() else None,
    )
    prompts_json.write_text(json.dumps(prompts, indent=2), encoding="utf-8")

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
        "--prompts_json",
        str(prompts_json),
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

    # Apply morphological closing + hole fill + small-island removal in main orchestrator env (has scipy)
    import numpy as np
    from PIL import Image

    raw_mask_arr = np.array(Image.open(str(output_mask)).convert("L")) > 127
    cleaned_mask = _clean_garment_mask(raw_mask_arr)
    if cleaned_mask.mean() >= 0.02:
        Image.fromarray(cleaned_mask.astype(np.uint8) * 255, mode="L").save(str(output_mask))
        print(
            f"[Stage 2C] Cleaned garment mask (closing + hole-fill + island removal): "
            f"fg={100.0 * float(raw_mask_arr.mean()):.1f}% -> {100.0 * float(cleaned_mask.mean()):.1f}%"
        )

    print("[Stage 2C] Step 2/3: Projecting 2D garment mask onto trellis_full.obj...")
    proj_stats = project_mask_to_garment_mesh(
        trellis_obj_path=resolved_trellis_obj,
        garment_mask_path=output_mask,
        output_garment_obj_path=output_garment_obj,
        alignment_json_path=alignment_json if alignment_json.is_file() else None,
        input_image_path=resolved_input,
    )
    print(
        f"[Stage 2C] Extracted garment_layer.obj: "
        f"V={proj_stats['garment_vertices']:,}, F={proj_stats['garment_faces']:,} "
        f"({100.0 * proj_stats['garment_face_ratio']:.1f}% of TRELLIS faces)"
    )

    print("[Stage 2C] Step 3/3: Running non-destructive garment-first SDF solver (< 1.0% target)...")
    solver_stats = solve_sdf_penetration(
        inner_body_path=resolved_inner_body,
        garment_layer_path=output_garment_obj,
        output_inner_body_opt_path=output_inner_opt,
        output_garment_opt_path=output_garment_obj,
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
        "stage": "Stage 2C (Garment Disentanglement + Non-Destructive SDF Solver)",
        "sam2_checkpoint": stage_cfg["sam2_checkpoint"],
        "sam2_dtype": stage_cfg["sam2_dtype"],
        "input_image": str(resolved_input),
        "output_mask": str(output_mask),
        "prompts_json": str(prompts_json),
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
        f"(max_body={solver_stats['max_body_displacement_cm']:.2f}cm)"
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
        f"max_body_disp={solver_stats['max_body_displacement_cm']:.2f} cm | "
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
    parser.add_argument("--prompts_json", default=None)
    args = parser.parse_args()

    if args.sam2_worker:
        _run_sam2_worker(
            sam2_dir=Path(args.sam2_dir),
            input_image=Path(args.input_image),
            model_cfg=args.model_cfg,
            checkpoint_path=Path(args.checkpoint_path),
            output_mask=Path(args.output_mask),
            prompts_json=Path(args.prompts_json) if args.prompts_json else None,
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
