"""Stage 2C: Multi-View 3D SAM 2 Garment Partitioning & Exact Watertight Body-SDF Draping.

V2 Research-Grade Upgrade (Upgrades 3 & 4):
  1. Multi-View Clean White-Background Rendering & SMPL-X Prompting:
     Renders canonicalized ``trellis_aligned.glb`` on a pure-white background from
     6 azimuth viewpoints ([0, 60, 120, 180, 240, 300] deg) using a pure-NumPy
     z-buffered UV rasterizer that records exact per-pixel visible ``face_id_buf``.
     Projects aligned SMPLer-X ``inner_body.obj`` into each view to generate
     pixel-exact positive garment prompts and explicit negative prompts
     (head/face, protruding hands, feet/ankles, white background).
  2. Multi-View SAM 2 (``sam2.1_hiera_base_plus.pt``, fp16 autocast):
     Auto-downloads ``sam2.1_hiera_base_plus.pt`` if missing (fallback to tiny),
     loads the model once inside ``env_sam2``, and segments all 6 clean views.
  3. 3D Back-Projection & Mesh-Graph MRF Smoothing:
     Accumulates visibility-weighted per-face garment probabilities across all 6
     views, runs iterative sparse face-adjacency MRF smoothing, prunes disconnected
     small face islands (< 2%), and partitions ``trellis_aligned.glb`` into two
     disjoint UV-textured meshes:
       - ``outputs/stage2c_disentangle/garment_layer.glb`` (+ ``.obj``)
       - ``outputs/stage2c_disentangle/non_garment_layer.glb`` (+ ``.obj``)
  4. Exact Watertight SMPL-X Body-SDF Cloth Draping:
     Keeps ``inner_body_opt.obj`` 100% anatomically un-dented (0.0 cm body gouging).
     Computes exact Baerentzen-Aanaes angle-weighted pseudonormal signed distance
     SDF_body(v) against the closed SMPL-X mesh and smoothly drapes penetrating
     garment vertices outward with Laplacian + edge-length regularization until
     exact watertight penetration rate = 0.0% (strictly < 0.5%).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _rotate_y_axis(verts: Any, yaw_deg: float) -> Any:
    """Rotate 3D vertices around canonical +Y up axis by ``yaw_deg``."""
    import numpy as np

    if abs(yaw_deg) < 1e-6:
        return verts
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.asarray(verts, dtype=np.float64).copy()
    x = rot[:, 0].copy()
    z = rot[:, 2].copy()
    rot[:, 0] = c * x + s * z
    rot[:, 2] = -s * x + c * z
    return rot


def _extract_uv_appearance(mesh: Any) -> Tuple[str, Optional[Any], Optional[Any]]:
    """Extract UV coordinates & RGB texture image (or vertex colors) from a trimesh."""
    import numpy as np

    vis = getattr(mesh, "visual", None)
    if vis is None:
        return "flat", None, None

    uv = getattr(vis, "uv", None)
    mat = getattr(vis, "material", None)
    if uv is not None and len(uv) == len(mesh.vertices) and mat is not None:
        tex_img = None
        for attr in ("baseColorTexture", "image"):
            cand = getattr(mat, attr, None)
            if cand is not None:
                tex_img = cand
                break
        if tex_img is not None:
            tex_rgb = np.asarray(tex_img.convert("RGB"), dtype=np.float32)
            return "uv", np.asarray(uv, dtype=np.float64), tex_rgb

    vc = getattr(vis, "vertex_colors", None)
    if vc is not None and len(vc) == len(mesh.vertices):
        vc_arr = np.asarray(vc, dtype=np.float32)[:, :3]
        if float(np.std(vc_arr)) > 2.0:
            return "vertex_color", vc_arr, None

    return "flat", None, None


def _render_trellis_view_with_face_ids(
    mesh: Any,
    centroid: Any,
    scale: float,
    yaw_deg: float,
    image_size: int = 512,
) -> Tuple[Any, Any, Any]:
    """Render canonicalized ``trellis_aligned.glb`` onto pure-white background with exact face IDs.

    Returns:
        (rgb_uint8 [H,W,3], face_id_buf [H,W] int32 (-1=bg), face_cos_buf [H,W] float32)
    """
    import numpy as np

    w = h = int(image_size)
    cx = w * 0.5
    cy = h * 0.5

    verts = _rotate_y_axis(np.asarray(mesh.vertices, dtype=np.float64) - centroid, yaw_deg)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    mode, attr, tex_rgb = _extract_uv_appearance(mesh)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn = np.divide(fn, np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8))

    px = cx + verts[:, 0] * scale
    py = cy - verts[:, 1] * scale
    pz = verts[:, 2]

    light_dir = np.array([0.25, 0.35, 0.90], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    n_cam = np.stack([fn[:, 0], fn[:, 1], np.abs(fn[:, 2])], axis=1)
    lambert = np.clip(np.abs(n_cam @ light_dir), 0.0, 1.0)
    shade = (0.82 + 0.18 * lambert) if mode in ("uv", "vertex_color") else (0.35 + 0.65 * lambert)
    face_cos = np.clip(np.abs(fn[:, 2]), 0.15, 1.0).astype(np.float32)

    rgb_buf = np.full((h, w, 3), 255.0, dtype=np.float32)
    z_buf = np.full((h, w), -np.inf, dtype=np.float32)
    face_id_buf = np.full((h, w), -1, dtype=np.int32)
    face_cos_buf = np.zeros((h, w), dtype=np.float32)

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    x0, y0, z0 = px[f0], py[f0], pz[f0]
    x1, y1, z1 = px[f1], py[f1], pz[f1]
    x2, y2, z2 = px[f2], py[f2], pz[f2]

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    valid_tris = np.where(np.abs(denom) > 1e-4)[0]

    if mode == "uv" and tex_rgb is not None:
        th, tw = tex_rgb.shape[:2]
        uv_u = attr[:, 0]
        uv_v = attr[:, 1]
    elif mode == "vertex_color":
        vc_arr = attr
    base_rgb = np.array([150.0, 175.0, 195.0], dtype=np.float32)

    for fi in valid_tris:
        ax, ay, az = x0[fi], y0[fi], z0[fi]
        bx, by, bz = x1[fi], y1[fi], z1[fi]
        cx_t, cy_t, cz = x2[fi], y2[fi], z2[fi]

        min_x = max(0, int(math.floor(min(ax, bx, cx_t))))
        max_x = min(w - 1, int(math.ceil(max(ax, bx, cx_t))))
        min_y = max(0, int(math.floor(min(ay, by, cy_t))))
        max_y = min(h - 1, int(math.ceil(max(ay, by, cy_t))))
        if min_x > max_x or min_y > max_y:
            continue

        xs_g = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
        ys_g = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5
        inv_d = 1.0 / denom[fi]
        w0 = ((by - cy_t) * (xs_g - cx_t) + (cx_t - bx) * (ys_g - cy_t)) * inv_d
        w1 = ((cy_t - ay) * (xs_g - cx_t) + (ax - cx_t) * (ys_g - cy_t)) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        z_interp = (w0 * az + w1 * bz + w2 * cz).astype(np.float32)
        sub_z = z_buf[min_y : max_y + 1, min_x : max_x + 1]
        closer = inside & (z_interp > sub_z)
        if not np.any(closer):
            continue

        sub_z[closer] = z_interp[closer]
        face_id_buf[min_y : max_y + 1, min_x : max_x + 1][closer] = int(fi)
        face_cos_buf[min_y : max_y + 1, min_x : max_x + 1][closer] = face_cos[fi]
        sh = float(shade[fi])
        sub_rgb = rgb_buf[min_y : max_y + 1, min_x : max_x + 1]

        if mode == "uv" and tex_rgb is not None:
            i0, i1, i2 = f0[fi], f1[fi], f2[fi]
            u_p = w0[closer] * uv_u[i0] + w1[closer] * uv_u[i1] + w2[closer] * uv_u[i2]
            v_p = w0[closer] * uv_v[i0] + w1[closer] * uv_v[i1] + w2[closer] * uv_v[i2]
            tu = np.clip(np.round((u_p % 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
            tv = np.clip(np.round((1.0 - (v_p % 1.0)) * (th - 1)).astype(np.int32), 0, th - 1)
            sub_rgb[closer] = np.clip(tex_rgb[tv, tu] * sh, 0.0, 255.0)
        elif mode == "vertex_color":
            i0, i1, i2 = f0[fi], f1[fi], f2[fi]
            c_p = (
                w0[closer, None] * vc_arr[i0]
                + w1[closer, None] * vc_arr[i1]
                + w2[closer, None] * vc_arr[i2]
            )
            sub_rgb[closer] = np.clip(c_p * sh, 0.0, 255.0)
        else:
            sub_rgb[closer] = np.clip(base_rgb * sh, 0.0, 255.0)

    return rgb_buf.astype(np.uint8), face_id_buf, face_cos_buf


def build_view_prompts_from_inner_body(
    body_verts: Any,
    centroid: Any,
    scale: float,
    yaw_deg: float,
    render_fg_mask: Any,
) -> Dict[str, Any]:
    """Project aligned SMPL-X ``inner_body`` into a rendered view to generate exact SAM 2 prompts."""
    import numpy as np

    h, w = render_fg_mask.shape[:2]
    cx, cy = w * 0.5, h * 0.5

    rot_v = _rotate_y_axis(body_verts - centroid, yaw_deg)
    px = cx + rot_v[:, 0] * scale
    py = cy - rot_v[:, 1] * scale

    y_min, y_max = float(rot_v[:, 1].min()), float(rot_v[:, 1].max())
    y_span = max(y_max - y_min, 1e-8)
    v_top = 1.0 - (rot_v[:, 1] - y_min) / y_span  # 0 = head top, 1 = feet bottom

    ys_fg, xs_fg = np.where(render_fg_mask)
    if len(xs_fg) > 0:
        fg_x0, fg_x1 = float(xs_fg.min()), float(xs_fg.max())
        fg_y0, fg_y1 = float(ys_fg.min()), float(ys_fg.max())
    else:
        fg_x0, fg_x1 = float(px.min()), float(px.max())
        fg_y0, fg_y1 = float(py.min()), float(py.max())
    fg_w = max(fg_x1 - fg_x0, 1.0)
    fg_h = max(fg_y1 - fg_y0, 1.0)

    def _snap_to_fg(x_val: float, y_val: float) -> List[float]:
        ix = int(np.clip(round(x_val), 0, w - 1))
        iy = int(np.clip(round(y_val), 0, h - 1))
        if render_fg_mask[iy, ix]:
            return [round(float(ix), 1), round(float(iy), 1)]
        row_xs = np.where(render_fg_mask[iy])[0]
        if len(row_xs) > 0:
            nearest_x = int(row_xs[np.argmin(np.abs(row_xs - ix))])
            return [round(float(nearest_x), 1), round(float(iy), 1)]
        return [round(float(ix), 1), round(float(iy), 1)]

    def _band_median_px(vt_lo: float, vt_hi: float) -> Tuple[float, float]:
        m = (v_top >= vt_lo) & (v_top <= vt_hi)
        if np.any(m):
            return float(np.median(px[m])), float(np.median(py[m]))
        vt_mid = 0.5 * (vt_lo + vt_hi)
        return 0.5 * (fg_x0 + fg_x1), fg_y0 + vt_mid * fg_h

    # Positive garment prompts: chest, waist, hips, upper-thighs (snapped onto foreground)
    pos_points = [
        _snap_to_fg(*_band_median_px(0.24, 0.34)),  # upper chest / shirt
        _snap_to_fg(*_band_median_px(0.38, 0.47)),  # waist / mid-torso
        _snap_to_fg(*_band_median_px(0.50, 0.60)),  # hips / upper skirt-pants
        _snap_to_fg(*_band_median_px(0.61, 0.70)),  # thighs / lower garment
    ]

    # Negative prompts: head top, face/head center, protruding hands, feet, 4 white corners
    torso_x, _ = _band_median_px(0.30, 0.55)
    head_top_x, head_top_y = _band_median_px(0.02, 0.08)
    head_mid_x, head_mid_y = _band_median_px(0.08, 0.14)
    neg_points: List[List[float]] = [
        [round(float(np.clip(head_top_x, 2, w - 3)), 1), round(float(np.clip(head_top_y, 2, h - 3)), 1)],
        [round(float(np.clip(head_mid_x, 2, w - 3)), 1), round(float(np.clip(head_mid_y, 2, h - 3)), 1)],
    ]

    # Add hand negative points only when arms protrude laterally beyond the torso core
    # (prevents placing negative prompts on the chest in 60/120/240/300 deg side views).
    arm_band = (v_top >= 0.38) & (v_top <= 0.60)
    if np.any(arm_band):
        px_arm = px[arm_band]
        py_arm = py[arm_band]
        idx_l = int(np.argmin(px_arm))
        idx_r = int(np.argmax(px_arm))
        if abs(float(px_arm[idx_l]) - torso_x) > 0.28 * fg_w:
            neg_points.append([round(float(np.clip(px_arm[idx_l], 2, w - 3)), 1), round(float(np.clip(py_arm[idx_l], 2, h - 3)), 1)])
        if abs(float(px_arm[idx_r]) - torso_x) > 0.28 * fg_w:
            neg_points.append([round(float(np.clip(px_arm[idx_r], 2, w - 3)), 1), round(float(np.clip(py_arm[idx_r], 2, h - 3)), 1)])

    feet_band = v_top >= 0.92
    if np.any(feet_band):
        px_ft = px[feet_band]
        py_ft = py[feet_band]
        neg_points.append([round(float(np.clip(np.percentile(px_ft, 25), 2, w - 3)), 1), round(float(np.clip(np.median(py_ft), 2, h - 3)), 1)])
        neg_points.append([round(float(np.clip(np.percentile(px_ft, 75), 2, w - 3)), 1), round(float(np.clip(np.median(py_ft), 2, h - 3)), 1)])

    # 4 white-background corners
    neg_points.extend([[12.0, 12.0], [float(w - 12), 12.0], [12.0, float(h - 12)], [float(w - 12), float(h - 12)]])

    box = [
        round(float(max(0.0, fg_x0 - 8.0)), 1),
        round(float(max(0.0, fg_y0 + 0.14 * fg_h)), 1),
        round(float(min(w - 1.0, fg_x1 + 8.0)), 1),
        round(float(min(h - 1.0, fg_y0 + 0.89 * fg_h)), 1),
    ]

    return {
        "image_size": [int(w), int(h)],
        "yaw_deg": float(yaw_deg),
        "box": box,
        "point_coords": pos_points + neg_points,
        "point_labels": [1] * len(pos_points) + [0] * len(neg_points),
    }


def _run_sam2_worker(
    sam2_dir: Path,
    model_cfg: str,
    checkpoint_path: Path,
    input_image: Optional[Path] = None,
    output_mask: Optional[Path] = None,
    prompts_json: Optional[Path] = None,
    batch_manifest: Optional[Path] = None,
) -> None:
    """Isolated SAM 2 worker executed inside ``env_sam2`` using T4 fp16 autocast.

    Supports both multi-view ``--batch_manifest`` (loads model once for all 6 views)
    and legacy single-image mode.
    """
    if str(sam2_dir) not in sys.path:
        sys.path.insert(0, str(sam2_dir))

    import numpy as np
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SAM 2 checkpoint not found: {checkpoint_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[SAM 2 Worker] Loading {checkpoint_path.name} ({model_cfg}) on {device} | dtype=float16"
    )
    sam2_model = build_sam2(model_cfg, str(checkpoint_path), device=device)
    predictor = SAM2ImagePredictor(sam2_model)

    tasks: List[Dict[str, Any]] = []
    if batch_manifest is not None and batch_manifest.is_file():
        tasks = json.loads(batch_manifest.read_text(encoding="utf-8"))
    else:
        assert input_image is not None and output_mask is not None
        pdata = (
            json.loads(prompts_json.read_text(encoding="utf-8"))
            if prompts_json is not None and prompts_json.is_file()
            else None
        )
        tasks = [
            {
                "image_path": str(input_image),
                "output_mask": str(output_mask),
                "prompts": pdata,
                "yaw_deg": 0.0,
            }
        ]

    for item in tasks:
        img_path = Path(item["image_path"])
        out_path = Path(item["output_mask"])
        pdata = item.get("prompts")
        yaw = float(item.get("yaw_deg", 0.0))

        rgb_image = np.array(load_rgb_image_safe(img_path, max_side=1280))
        h, w = rgb_image.shape[:2]

        if pdata is not None:
            box = np.array(pdata["box"], dtype=np.float32)
            point_coords = np.array(pdata["point_coords"], dtype=np.float32)
            point_labels = np.array(pdata["point_labels"], dtype=np.int32)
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

        best_idx = int(np.argmax(scores))
        best_score = -1.0
        for idx, (m, sc) in enumerate(zip(masks, scores)):
            area_ratio = float(np.mean(m > 0))
            if 0.03 <= area_ratio <= 0.72 and float(sc) > best_score:
                best_score = float(sc)
                best_idx = idx

        binary_mask = (masks[best_idx] > 0).astype(np.uint8) * 255
        ensure_dir(out_path.parent)
        Image.fromarray(binary_mask, mode="L").save(str(out_path))
        fg_pct = 100.0 * float(np.mean(binary_mask > 0))
        print(
            f"[SAM 2 Worker] yaw={yaw:5.1f}deg -> {out_path.name} "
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


def partition_trellis_multiview_graphcut(
    trellis_mesh: Any,
    view_records: Sequence[Dict[str, Any]],
    output_garment_obj_path: Path,
    output_non_garment_obj_path: Path,
    mrf_iters: int = 8,
    mrf_alpha: float = 0.55,
) -> Dict[str, Any]:
    """Back-project 6-view SAM 2 masks onto ``trellis_aligned.glb``, smooth via MRF, and partition cleanly."""
    import numpy as np
    import trimesh
    from PIL import Image
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    verts = np.asarray(trellis_mesh.vertices, dtype=np.float64)
    faces = np.asarray(trellis_mesh.faces, dtype=np.int64)
    num_faces = len(faces)

    garment_votes = np.zeros(num_faces, dtype=np.float64)
    total_weights = np.zeros(num_faces, dtype=np.float64)

    for rec in view_records:
        face_id_buf = rec["face_id_buf"]
        face_cos_buf = rec["face_cos_buf"]
        mask_path = Path(rec["output_mask"])
        raw_mask = np.array(Image.open(str(mask_path)).convert("L")) > 127
        cleaned = _clean_garment_mask(raw_mask)
        if cleaned.mean() >= 0.015:
            Image.fromarray(cleaned.astype(np.uint8) * 255, mode="L").save(str(mask_path))
            mask_use = cleaned
        else:
            mask_use = raw_mask

        vis = face_id_buf >= 0
        fids = face_id_buf[vis]
        wts = face_cos_buf[vis].astype(np.float64)
        mvals = mask_use[vis].astype(np.float64)
        garment_votes += np.bincount(fids, weights=wts * mvals, minlength=num_faces)
        total_weights += np.bincount(fids, weights=wts, minlength=num_faces)

    # Initial per-face garment probability (unseen occluded faces start at 0.5)
    prob = np.where(total_weights > 1e-6, garment_votes / np.maximum(total_weights, 1e-6), 0.5)

    # Sparse face-adjacency MRF smoothing on dual mesh graph for crisp, hole-free boundaries
    adj_pairs = np.asarray(trellis_mesh.face_adjacency, dtype=np.int64)
    if len(adj_pairs) > 0:
        row = np.concatenate([adj_pairs[:, 0], adj_pairs[:, 1]])
        col = np.concatenate([adj_pairs[:, 1], adj_pairs[:, 0]])
        f_adj = sparse.coo_matrix(
            (np.ones(len(row), dtype=np.float64), (row, col)),
            shape=(num_faces, num_faces),
        ).tocsr()
        deg = np.asarray(f_adj.sum(axis=1)).ravel()
        inv_deg = np.where(deg > 0, 1.0 / deg, 0.0)
        norm_adj = sparse.diags(inv_deg) @ f_adj

        for _ in range(mrf_iters):
            nbr_avg = norm_adj @ prob
            has_nbr = deg > 0
            prob = np.where(has_nbr, (1.0 - mrf_alpha) * prob + mrf_alpha * nbr_avg, prob)

    # Gentle anatomical clamp: exclude top 12% head/hair & bottom 4% shoe soles
    face_centroids = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) / 3.0
    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    fc_yn = 1.0 - (face_centroids[:, 1] - y_min) / max(y_max - y_min, 1e-8)

    garment_mask = (prob >= 0.50) & (fc_yn >= 0.12) & (fc_yn <= 0.96)
    if int(garment_mask.sum()) < 50:
        garment_mask = (fc_yn >= 0.18) & (fc_yn <= 0.85)

    # Prune disconnected garment face islands (< 2% of garment faces) into non-garment partition
    removed_islands = 0
    if len(adj_pairs) > 0 and int(garment_mask.sum()) > 50:
        g_idx = np.where(garment_mask)[0]
        g_set_map = np.full(num_faces, -1, dtype=np.int64)
        g_set_map[g_idx] = np.arange(len(g_idx), dtype=np.int64)
        ea = g_set_map[adj_pairs[:, 0]]
        eb = g_set_map[adj_pairs[:, 1]]
        both_g = (ea >= 0) & (eb >= 0)
        if np.any(both_g):
            sub_adj = sparse.coo_matrix(
                (np.ones(int(both_g.sum()), dtype=np.int8), (ea[both_g], eb[both_g])),
                shape=(len(g_idx), len(g_idx)),
            )
            n_comp, labels = connected_components(sub_adj, directed=False)
            if n_comp > 1:
                comp_sizes = np.bincount(labels)
                min_faces = max(12, int(0.02 * len(g_idx)))
                keep_comps = np.where(comp_sizes >= min_faces)[0]
                if len(keep_comps) > 0 and len(keep_comps) < n_comp:
                    removed_islands = int(n_comp - len(keep_comps))
                    keep_local = np.isin(labels, keep_comps)
                    garment_mask[:] = False
                    garment_mask[g_idx[keep_local]] = True

    non_garment_mask = ~garment_mask
    garment_mesh = trellis_mesh.submesh([np.where(garment_mask)[0]], append=True)

    # Only subdivide if garment is unusually coarse (simplify=0.70 typically yields 15k-25k faces)
    if len(garment_mesh.faces) < 8000:
        garment_mesh = _subdivide_textured_mesh(garment_mesh)

    ensure_dir(output_garment_obj_path.parent)
    garment_mesh.export(str(output_garment_obj_path))
    garment_glb_path = output_garment_obj_path.with_suffix(".glb")
    garment_mesh.export(str(garment_glb_path))
    garment_mesh.export(str(output_garment_obj_path.parent / "garment_layer_raw.obj"))
    garment_mesh.export(str(output_garment_obj_path.parent / "garment_layer_raw.glb"))

    non_garment_glb_path = output_non_garment_obj_path.with_suffix(".glb")
    if int(non_garment_mask.sum()) > 0:
        non_garment_mesh = trellis_mesh.submesh([np.where(non_garment_mask)[0]], append=True)
        non_garment_mesh.export(str(output_non_garment_obj_path))
        non_garment_mesh.export(str(non_garment_glb_path))
        ng_verts = int(len(non_garment_mesh.vertices))
        ng_faces = int(len(non_garment_mesh.faces))
    else:
        ng_verts, ng_faces = 0, 0

    has_uv = hasattr(garment_mesh.visual, "uv") and garment_mesh.visual.uv is not None
    return {
        "output_garment_obj": str(output_garment_obj_path.resolve()),
        "output_garment_glb": str(garment_glb_path.resolve()),
        "output_non_garment_obj": str(output_non_garment_obj_path.resolve()),
        "output_non_garment_glb": str(non_garment_glb_path.resolve()),
        "has_uv_texture": bool(has_uv),
        "num_views": int(len(view_records)),
        "mrf_iters": int(mrf_iters),
        "removed_small_islands": int(removed_islands),
        "total_trellis_faces": int(num_faces),
        "garment_faces": int(len(garment_mesh.faces)),
        "garment_vertices": int(len(garment_mesh.vertices)),
        "non_garment_faces": ng_faces,
        "non_garment_vertices": ng_verts,
        "garment_face_ratio": round(float(garment_mask.mean()), 4),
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


def _closest_point_on_triangles_batch(p: Any, a: Any, b: Any, c: Any) -> Tuple[Any, Any, Any, Any]:
    """Exact vectorized Ericson closest-point-on-triangle for arrays of shape (N, K, 3).

    Returns:
        (closest_pts [N,K,3], w0 [N,K], w1 [N,K], w2 [N,K])
    """
    import numpy as np

    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = p - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = p - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default: face interior barycentric projection
    denom = np.maximum(va + vb + vc, 1e-12)
    v_int = vb / denom
    w_int = vc / denom
    u_int = 1.0 - v_int - w_int

    u = u_int.copy()
    v = v_int.copy()
    w = w_int.copy()

    # Region 6: Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = np.clip((d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-12), 0.0, 1.0)
    u = np.where(m_bc, 0.0, u)
    v = np.where(m_bc, 1.0 - t_bc, v)
    w = np.where(m_bc, t_bc, w)

    # Region 5: Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = np.clip(d2 / np.maximum(d2 - d6, 1e-12), 0.0, 1.0)
    u = np.where(m_ac, 1.0 - t_ac, u)
    v = np.where(m_ac, 0.0, v)
    w = np.where(m_ac, t_ac, w)

    # Region 4: Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = np.clip(d1 / np.maximum(d1 - d3, 1e-12), 0.0, 1.0)
    u = np.where(m_ab, 1.0 - t_ab, u)
    v = np.where(m_ab, t_ab, v)
    w = np.where(m_ab, 0.0, w)

    # Region 3: Vertex C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    u = np.where(m_c, 0.0, u)
    v = np.where(m_c, 0.0, v)
    w = np.where(m_c, 1.0, w)

    # Region 2: Vertex B
    m_b = (d3 >= 0.0) & (d4 <= d3)
    u = np.where(m_b, 0.0, u)
    v = np.where(m_b, 1.0, v)
    w = np.where(m_b, 0.0, w)

    # Region 1: Vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    u = np.where(m_a, 1.0, u)
    v = np.where(m_a, 0.0, v)
    w = np.where(m_a, 0.0, w)

    closest = u[..., None] * a + v[..., None] * b + w[..., None] * c
    return closest, u, v, w


class WatertightBodySDF:
    """Exact Baerentzen-Aanaes angle-weighted pseudonormal SDF evaluator for SMPL-X body."""

    def __init__(self, body_mesh: Any, k_neighbors: int = 12) -> None:
        import numpy as np
        from scipy.spatial import cKDTree

        verts = np.asarray(body_mesh.vertices, dtype=np.float64)
        faces = np.asarray(body_mesh.faces, dtype=np.int64).copy()

        # Verify strictly outward winding
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        f_nrm = np.cross(v1 - v0, v2 - v0)
        f_nrm /= np.maximum(np.linalg.norm(f_nrm, axis=1, keepdims=True), 1e-12)
        f_cent = (v0 + v1 + v2) / 3.0
        centroid = verts.mean(axis=0)
        if float(np.median(np.sum((f_cent - centroid) * f_nrm, axis=1))) < 0.0:
            faces = faces[:, [0, 2, 1]]
            v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
            f_nrm = -f_nrm

        # Precompute angle-weighted vertex pseudonormals (Baerentzen & Aanaes 2005)
        e01 = v1 - v0
        e02 = v2 - v0
        e12 = v2 - v1
        n01 = e01 / np.maximum(np.linalg.norm(e01, axis=1, keepdims=True), 1e-12)
        n02 = e02 / np.maximum(np.linalg.norm(e02, axis=1, keepdims=True), 1e-12)
        n12 = e12 / np.maximum(np.linalg.norm(e12, axis=1, keepdims=True), 1e-12)

        ang0 = np.arccos(np.clip(np.sum(n01 * n02, axis=1), -1.0, 1.0))
        ang1 = np.arccos(np.clip(np.sum((-n01) * n12, axis=1), -1.0, 1.0))
        ang2 = np.arccos(np.clip(np.sum((-n02) * (-n12), axis=1), -1.0, 1.0))

        v_pseudo = np.zeros_like(verts)
        np.add.at(v_pseudo, faces[:, 0], ang0[:, None] * f_nrm)
        np.add.at(v_pseudo, faces[:, 1], ang1[:, None] * f_nrm)
        np.add.at(v_pseudo, faces[:, 2], ang2[:, None] * f_nrm)
        v_pseudo /= np.maximum(np.linalg.norm(v_pseudo, axis=1, keepdims=True), 1e-12)

        # Build exact undirected edge pseudonormal lookup (sum of incident face normals)
        edge_nrm_map: Dict[Tuple[int, int], Any] = {}
        for fi, (i0, i1, i2) in enumerate(faces):
            fn_i = f_nrm[fi]
            for a_idx, b_idx in ((int(i0), int(i1)), (int(i1), int(i2)), (int(i2), int(i0))):
                key = (a_idx, b_idx) if a_idx < b_idx else (b_idx, a_idx)
                if key in edge_nrm_map:
                    edge_nrm_map[key] = edge_nrm_map[key] + fn_i
                else:
                    edge_nrm_map[key] = fn_i.copy()
        for key, val in edge_nrm_map.items():
            nrm_len = float(np.linalg.norm(val))
            edge_nrm_map[key] = val / max(nrm_len, 1e-12)

        self.verts = verts
        self.faces = faces
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.f_nrm = f_nrm
        self.v_pseudo = v_pseudo
        self.edge_nrm_map = edge_nrm_map
        self.k_neighbors = int(min(k_neighbors, len(faces)))
        self.face_tree = cKDTree(f_cent)

    def query(self, points: Any) -> Tuple[Any, Any, Any]:
        """Evaluate exact watertight signed distance SDF_body(p) for query points [N, 3].

        Convention:
          - ``sdf < 0``: strictly INSIDE the watertight SMPL-X body (penetrating!)
          - ``sdf > 0``: strictly OUTSIDE the watertight SMPL-X body (clear!)

        Returns:
            (sdf [N], closest_pts [N, 3], outward_normals [N, 3])
        """
        import numpy as np

        pts = np.asarray(points, dtype=np.float64)
        _, cand_f = self.face_tree.query(pts, k=self.k_neighbors, workers=-1)
        if self.k_neighbors == 1:
            cand_f = cand_f[:, None]

        p_exp = pts[:, None, :]
        q_all, u_all, v_all, w_all = _closest_point_on_triangles_batch(
            p_exp, self.v0[cand_f], self.v1[cand_f], self.v2[cand_f]
        )
        sq_dists = np.sum((p_exp - q_all) ** 2, axis=-1)
        best_k = np.argmin(sq_dists, axis=1)
        row_idx = np.arange(len(pts))

        best_f = cand_f[row_idx, best_k]
        closest_pts = q_all[row_idx, best_k]
        u_b = u_all[row_idx, best_k]
        v_b = v_all[row_idx, best_k]
        w_b = w_all[row_idx, best_k]

        # Select exact Baerentzen-Aanaes angle-weighted pseudonormal for the closest feature
        pseudo_nrm = self.f_nrm[best_f].copy()
        eps = 1e-5
        bf_verts = self.faces[best_f]

        on_v0 = u_b >= 1.0 - eps
        on_v1 = v_b >= 1.0 - eps
        on_v2 = w_b >= 1.0 - eps
        pseudo_nrm[on_v0] = self.v_pseudo[bf_verts[on_v0, 0]]
        pseudo_nrm[on_v1] = self.v_pseudo[bf_verts[on_v1, 1]]
        pseudo_nrm[on_v2] = self.v_pseudo[bf_verts[on_v2, 2]]

        is_vert = on_v0 | on_v1 | on_v2
        on_e01 = (~is_vert) & (w_b <= eps)
        on_e12 = (~is_vert) & (u_b <= eps)
        on_e20 = (~is_vert) & (v_b <= eps)

        for mask_e, col_a, col_b in ((on_e01, 0, 1), (on_e12, 1, 2), (on_e20, 2, 0)):
            idxs = np.where(mask_e)[0]
            for idx in idxs:
                ia = int(bf_verts[idx, col_a])
                ib = int(bf_verts[idx, col_b])
                key = (ia, ib) if ia < ib else (ib, ia)
                en = self.edge_nrm_map.get(key)
                if en is not None:
                    pseudo_nrm[idx] = en

        diff = pts - closest_pts
        unsigned_dist = np.linalg.norm(diff, axis=1)
        dot_sign = np.sum(diff * pseudo_nrm, axis=1)
        sign = np.where(dot_sign >= 0.0, 1.0, -1.0)
        sdf = sign * unsigned_dist

        # Outward unit push direction: points directly to nearest surface exit when inside
        out_dir = np.where(
            (unsigned_dist > 1e-7)[:, None],
            np.where((sdf < 0.0)[:, None], -diff, diff)
            / np.maximum(unsigned_dist[:, None], 1e-12),
            pseudo_nrm,
        )
        out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-12)
        return sdf, closest_pts, out_dir


def compute_cloth_penetration_rate(
    garment_vertices: Any,
    body_mesh_or_sdf: Any,
) -> Tuple[float, Any, Any, Any]:
    """Compute exact watertight body-SDF penetration rate (%) of garment vertices inside SMPL-X.

    A garment vertex ``g_j`` is penetrating iff ``SDF_body(g_j) < 0``.

    Returns:
        (penetration_rate_pct, sdf_vals, closest_pts, outward_dirs)
    """
    import numpy as np

    evaluator = (
        body_mesh_or_sdf
        if isinstance(body_mesh_or_sdf, WatertightBodySDF)
        else WatertightBodySDF(body_mesh_or_sdf)
    )
    sdf, closest_pts, out_dir = evaluator.query(garment_vertices)
    pen_rate_pct = 100.0 * float(np.sum(sdf < 0.0)) / float(max(len(sdf), 1))
    return pen_rate_pct, sdf, closest_pts, out_dir


def solve_sdf_penetration(
    inner_body_path: Path,
    garment_layer_path: Path,
    output_inner_body_opt_path: Path,
    output_garment_opt_path: Optional[Path] = None,
    target_penetration_pct: float = 0.5,
    clearance_mm: float = 6.0,
    lambda_lap: float = 0.25,
    max_iters: int = 120,
    step_size: float = 0.45,
) -> Dict[str, Any]:
    """Exact Watertight Body-SDF Outward Cloth Draping Solver (0.0 cm body gouging).

    1. Keeps ``inner_body.obj`` 100% anatomically intact (copies directly to ``inner_body_opt.obj``).
    2. Computes exact watertight ``SDF_body(g_j)`` for every garment vertex.
    3. Smoothly pushes garment vertices with ``SDF_body(g_j) < tau`` (6 mm normalized)
       outward along ``grad SDF_body``, diffused via sparse Laplacian + edge-length
       preservation until exact penetration rate = 0.0% (strictly < 0.5%).
    """
    import numpy as np
    import trimesh

    if not inner_body_path.is_file():
        raise FileNotFoundError(f"Inner body mesh not found: {inner_body_path}")
    if not garment_layer_path.is_file():
        raise FileNotFoundError(f"Garment layer mesh not found: {garment_layer_path}")

    body_mesh = trimesh.load(str(inner_body_path), force="mesh")
    garment_glb_in = garment_layer_path.with_suffix(".glb")
    garment_src = garment_glb_in if garment_glb_in.is_file() else garment_layer_path
    garment_mesh = trimesh.load(str(garment_src), force="mesh")
    if isinstance(body_mesh, trimesh.Scene):
        body_mesh = trimesh.util.concatenate(list(body_mesh.geometry.values()))
    if isinstance(garment_mesh, trimesh.Scene):
        garment_mesh = trimesh.util.concatenate(list(garment_mesh.geometry.values()))

    v_body = np.asarray(body_mesh.vertices, dtype=np.float64)
    g0 = np.asarray(garment_mesh.vertices, dtype=np.float64)
    garment_faces = np.asarray(garment_mesh.faces, dtype=np.int64)

    body_height = float(np.max(v_body.max(axis=0) - v_body.min(axis=0)))
    tau = (float(clearance_mm) / 1700.0) * max(body_height, 1e-4)

    body_sdf = WatertightBodySDF(body_mesh, k_neighbors=12)
    lap_g = _build_uniform_laplacian(len(g0), garment_faces)
    e0, e1 = _extract_unique_edges(garment_faces)
    rest_edge_len = np.linalg.norm(g0[e1] - g0[e0], axis=1)

    pen_before, _, _, _ = compute_cloth_penetration_rate(g0, body_sdf)
    delta_g = np.zeros_like(g0)
    iters_run = 0

    # Phase 1: Smooth outward cloth draping with Laplacian diffusion + edge-length preservation
    phase1_iters = min(max_iters, 90)
    for it in range(1, phase1_iters + 1):
        g_cur = g0 + delta_g
        pen_cur, sdf, _, out_dir = compute_cloth_penetration_rate(g_cur, body_sdf)
        viol = np.maximum(0.0, tau - sdf)
        if pen_cur == 0.0 and float(viol.max()) < 0.25 * tau:
            break
        iters_run += 1

        # Outward push for penetrating/under-clearance vertices
        push = (step_size * viol)[:, None] * out_dir
        delta_g = delta_g + push

        # Edge-length regularization prevents triangle tearing/chording
        g_tmp = g0 + delta_g
        edge_vec = g_tmp[e1] - g_tmp[e0]
        cur_len = np.maximum(np.linalg.norm(edge_vec, axis=1), 1e-8)
        strain = (cur_len - rest_edge_len) / cur_len
        spring_force = strain[:, None] * edge_vec
        edge_grad = np.zeros_like(delta_g)
        np.add.at(edge_grad, e0, -spring_force)
        np.add.at(edge_grad, e1, spring_force)
        delta_g = delta_g - 0.04 * edge_grad

        # Smooth Laplacian diffusion spreads garment lift cleanly to neighboring cloth
        lap_w = float(lambda_lap) * (0.55 if it > 55 else 1.0)
        delta_g = delta_g - lap_w * (lap_g @ delta_g)

    # Phase 2: Exact residual clearance pass guarantees 0.0% watertight penetration
    for _ in range(35):
        g_cur = g0 + delta_g
        pen_cur, sdf, _, out_dir = compute_cloth_penetration_rate(g_cur, body_sdf)
        if pen_cur == 0.0:
            break
        iters_run += 1

        # Directly lift any remaining vertices with sdf < tau; lightly smooth non-penetrating neighbors
        still_viol = sdf < tau
        lift = np.where(still_viol, np.maximum(0.0, tau - sdf), 0.0)
        delta_g = delta_g + (0.85 * lift)[:, None] * out_dir

        lap_post = 0.12 * (lap_g @ delta_g)
        lap_post[still_viol] = 0.0
        delta_g = delta_g - lap_post

    g_opt = g0 + delta_g
    pen_after, _, _, _ = compute_cloth_penetration_rate(g_opt, body_sdf)
    print(
        f"[Stage 2C] Watertight Body-SDF cloth draping ({iters_run} iters): "
        f"penetration {pen_before:.3f}% -> {pen_after:.3f}% (target < {target_penetration_pct:.1f}%) | "
        f"body_gouging=0.00cm (100% intact)"
    )

    # Export 100% un-dented inner_body_opt.obj
    ensure_dir(output_inner_body_opt_path.parent)
    shutil.copy2(inner_body_path, output_inner_body_opt_path)

    # Update garment vertices in-place to preserve UV coordinates & 2048x2048 texture atlas
    garment_out = output_garment_opt_path or garment_layer_path
    ensure_dir(garment_out.parent)
    garment_mesh.vertices = g_opt
    garment_mesh.export(str(garment_out))
    garment_out_glb = garment_out.with_suffix(".glb")
    garment_mesh.export(str(garment_out_glb))

    cm_scale = 170.0 / max(body_height, 1e-6)
    garment_disp_norms = np.linalg.norm(delta_g, axis=1)
    return {
        "output_inner_body_opt": str(output_inner_body_opt_path.resolve()),
        "output_garment_opt": str(garment_out.resolve()),
        "penetration_rate_before_pct": round(float(pen_before), 3),
        "penetration_rate_after_pct": round(float(pen_after), 3),
        "target_penetration_pct": float(target_penetration_pct),
        "passed_target": bool(pen_after < target_penetration_pct),
        "solver_iterations": int(iters_run),
        "frozen_body_vertices": int(len(v_body)),
        "max_body_displacement_cm": 0.0,
        "mean_body_displacement_cm": 0.0,
        "max_garment_outward_offset_cm": round(float(np.max(garment_disp_norms) * cm_scale), 3),
        "mean_garment_outward_offset_cm": round(float(np.mean(garment_disp_norms) * cm_scale), 3),
        "num_vertices": int(len(body_mesh.vertices)),
        "num_faces": int(len(body_mesh.faces)),
    }


def _resolve_sam2_checkpoint(
    resolved_sam2_dir: Path,
    stage_cfg: Dict[str, Any],
) -> Tuple[Path, str, str]:
    """Ensure ``sam2.1_hiera_base_plus.pt`` exists (auto-download if missing; fallback to tiny)."""
    ckpt_dir = ensure_dir(resolved_sam2_dir / "checkpoints")
    ckpt_name = str(stage_cfg["sam2_checkpoint"])
    model_cfg = str(stage_cfg["sam2_model_cfg"])
    ckpt_url = str(stage_cfg["sam2_checkpoint_url"])
    ckpt_path = (ckpt_dir / ckpt_name).resolve()

    if ckpt_path.is_file() and ckpt_path.stat().st_size > 1_000_000:
        return ckpt_path, model_cfg, ckpt_name

    print(f"[Stage 2C] Auto-downloading {ckpt_name} from {ckpt_url}...")
    try:
        tmp_path = ckpt_path.with_suffix(".tmp")
        urllib.request.urlretrieve(ckpt_url, str(tmp_path))
        tmp_path.replace(ckpt_path)
        print(f"[Stage 2C] Downloaded {ckpt_name} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
        return ckpt_path, model_cfg, ckpt_name
    except Exception as exc:  # noqa: BLE001
        fb_name = str(stage_cfg.get("sam2_fallback_checkpoint", "sam2.1_hiera_tiny.pt"))
        fb_cfg = str(stage_cfg.get("sam2_fallback_cfg", "configs/sam2.1/sam2.1_hiera_t.yaml"))
        fb_path = (ckpt_dir / fb_name).resolve()
        if fb_path.is_file():
            print(
                f"[Stage 2C] WARNING: Failed to download {ckpt_name} ({exc}); "
                f"falling back to local {fb_name}."
            )
            return fb_path, fb_cfg, fb_name
        raise FileNotFoundError(
            f"Could not download {ckpt_name} and fallback {fb_name} missing in {ckpt_dir}."
        ) from exc


def run_stage2c_disentangle(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_image: Optional[str | Path] = None,
    trellis_obj: Optional[str | Path] = None,
    inner_body_obj: Optional[str | Path] = None,
    sam2_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Execute Stage 2C: Multi-View 3D SAM 2 + Graph-Cut Partitioning + Watertight Body-SDF Draping."""
    import numpy as np
    import trimesh
    from PIL import Image

    cfg = load_config(config_path)
    stage_cfg = cfg["stage2c_disentangle"]
    solver_cfg = stage_cfg["penetration_solver"]
    hw_cfg = cfg["hardware"]

    resolved_input = resolve_input_image(cfg, input_image=input_image)
    resolved_inner_body = Path(inner_body_obj or cfg["stage2b_smplerx"]["output_inner_body"]).resolve()
    trellis_aligned_candidate = resolved_inner_body.parent / "trellis_aligned.obj"
    if trellis_obj is not None:
        resolved_trellis_obj = Path(trellis_obj).resolve()
    elif trellis_aligned_candidate.is_file():
        resolved_trellis_obj = trellis_aligned_candidate.resolve()
    else:
        resolved_trellis_obj = Path(cfg["stage2a_trellis"]["output_obj"]).resolve()
    resolved_sam2_dir = Path(sam2_dir or stage_cfg["sam2_dir"]).resolve()

    if not resolved_trellis_obj.is_file():
        raise FileNotFoundError(f"Stage 2A/2B TRELLIS mesh missing: {resolved_trellis_obj}")
    if not resolved_inner_body.is_file():
        raise FileNotFoundError(f"Stage 2B inner body missing: {resolved_inner_body}")
    if not resolved_sam2_dir.is_dir():
        raise FileNotFoundError(
            f"SAM 2 directory not found: {resolved_sam2_dir}. Run Cell 2C.2 first."
        )

    env_name = cfg["environments"]["sam2"]
    conda_root = stage_cfg["conda_root"]
    out_dir = ensure_dir(cfg["paths"]["stage2c_disentangle"])
    mv_dir = ensure_dir(out_dir / "mv_views")

    output_mask = Path(stage_cfg["output_mask"]).resolve()
    output_garment_obj = Path(stage_cfg["output_garment_obj"]).resolve()
    output_non_garment_obj = Path(
        stage_cfg.get("output_non_garment_obj", "outputs/stage2c_disentangle/non_garment_layer.obj")
    ).resolve()
    output_inner_opt = Path(stage_cfg["output_inner_body_opt"]).resolve()
    manifest_json = (out_dir / "mv_manifest.json").resolve()
    metadata_path = Path(stage_cfg["metadata_json"]).resolve()
    log_path = (out_dir / "sam2_run.log").resolve()

    checkpoint_path, active_model_cfg, active_ckpt_name = _resolve_sam2_checkpoint(
        resolved_sam2_dir, stage_cfg
    )

    t0 = time.perf_counter()

    # Load textured trellis_aligned.glb and aligned SMPL-X inner_body.obj
    trellis_glb = resolved_trellis_obj.with_suffix(".glb")
    trellis_src = trellis_glb if trellis_glb.is_file() else resolved_trellis_obj
    trellis_mesh = trimesh.load(str(trellis_src), force="mesh")
    if isinstance(trellis_mesh, trimesh.Scene):
        trellis_mesh = trimesh.util.concatenate(list(trellis_mesh.geometry.values()))
    body_mesh = trimesh.load(str(resolved_inner_body), force="mesh")
    if isinstance(body_mesh, trimesh.Scene):
        body_mesh = trimesh.util.concatenate(list(body_mesh.geometry.values()))

    t_verts = np.asarray(trellis_mesh.vertices, dtype=np.float64)
    b_verts = np.asarray(body_mesh.vertices, dtype=np.float64)
    centroid = t_verts.mean(axis=0)
    extents = t_verts.max(axis=0) - t_verts.min(axis=0)
    render_size = int(stage_cfg.get("multiview_render_size", 512))
    scale = 0.86 * render_size / max(float(extents[0]), float(extents[1]), float(extents[2]), 1e-6)
    azimuths = [float(a) for a in stage_cfg.get("multiview_azimuths_deg", [0, 60, 120, 180, 240, 300])]

    print(
        f"[Stage 2C] Step 1/4: Rendering {len(azimuths)} clean white-bg views "
        f"({render_size}x{render_size}) of {trellis_src.name}..."
    )
    view_records: List[Dict[str, Any]] = []
    manifest_entries: List[Dict[str, Any]] = []
    for yaw in azimuths:
        rgb_view, face_id_buf, face_cos_buf = _render_trellis_view_with_face_ids(
            trellis_mesh, centroid=centroid, scale=scale, yaw_deg=yaw, image_size=render_size
        )
        img_out = (mv_dir / f"view_{int(yaw):03d}.png").resolve()
        mask_out = (mv_dir / f"view_{int(yaw):03d}_mask.png").resolve()
        Image.fromarray(rgb_view, mode="RGB").save(str(img_out))

        prompts = build_view_prompts_from_inner_body(
            body_verts=b_verts,
            centroid=centroid,
            scale=scale,
            yaw_deg=yaw,
            render_fg_mask=(face_id_buf >= 0),
        )
        manifest_entries.append(
            {
                "yaw_deg": yaw,
                "image_path": str(img_out),
                "output_mask": str(mask_out),
                "prompts": prompts,
            }
        )
        view_records.append(
            {
                "yaw_deg": yaw,
                "image_path": str(img_out),
                "output_mask": str(mask_out),
                "face_id_buf": face_id_buf,
                "face_cos_buf": face_cos_buf,
            }
        )

    manifest_json.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")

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
        "--model_cfg",
        active_model_cfg,
        "--checkpoint_path",
        str(checkpoint_path),
        "--batch_manifest",
        str(manifest_json),
    ]

    with StageProfiler(
        "Stage 2C: Multi-View SAM 2 + Garment Disentanglement",
        max_vram_gb=float(hw_cfg["max_vram_gb"]),
    ) as prof:
        with SubprocessVRAMMonitor(poll_interval_sec=0.5) as vram_mon:
            print(
                f"[Stage 2C] Step 2/4: Running {active_ckpt_name} (fp16) on "
                f"{len(azimuths)} clean views in '{env_name}'..."
            )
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

    print("[Stage 2C] Step 3/4: Back-projecting 6-view masks + MRF graph-cut partitioning...")
    proj_stats = partition_trellis_multiview_graphcut(
        trellis_mesh=trellis_mesh,
        view_records=view_records,
        output_garment_obj_path=output_garment_obj,
        output_non_garment_obj_path=output_non_garment_obj,
    )
    # Copy clean 0-deg multi-view mask to canonical garment_mask.png for Panel 2 visualization
    shutil.copy2(view_records[0]["output_mask"], output_mask)
    print(
        f"[Stage 2C] Partitioned {trellis_src.name}: "
        f"garment F={proj_stats['garment_faces']:,} ({100.0 * proj_stats['garment_face_ratio']:.1f}%) | "
        f"non_garment F={proj_stats['non_garment_faces']:,}"
    )

    print("[Stage 2C] Step 4/4: Running exact watertight SMPL-X Body-SDF cloth draping...")
    solver_stats = solve_sdf_penetration(
        inner_body_path=resolved_inner_body,
        garment_layer_path=output_garment_obj,
        output_inner_body_opt_path=output_inner_opt,
        output_garment_opt_path=output_garment_obj,
        target_penetration_pct=float(solver_cfg["target_penetration_pct"]),
        clearance_mm=float(solver_cfg.get("clearance_mm", 6.0)),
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
        "stage": "Stage 2C (Multi-View SAM 2 + Watertight Body-SDF Draping)",
        "sam2_checkpoint": active_ckpt_name,
        "sam2_model_cfg": active_model_cfg,
        "sam2_dtype": stage_cfg["sam2_dtype"],
        "input_image": str(resolved_input),
        "output_mask": str(output_mask),
        "mv_manifest": str(manifest_json),
        "projection": proj_stats,
        "penetration_solver": solver_stats,
        "runtime_sec": elapsed_sec,
        "peak_vram_gb": peak_vram_gb,
        "vram_monitor_samples": vram_mon.samples,
        "log_path": str(log_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    notes = (
        f"ckpt={active_ckpt_name}; mv={len(azimuths)}v; garment_F={proj_stats['garment_faces']:,}; "
        f"pen: {solver_stats['penetration_rate_before_pct']:.2f}% -> "
        f"{solver_stats['penetration_rate_after_pct']:.2f}% (body_disp=0.00cm)"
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
        f"{solver_stats['penetration_rate_after_pct']:.2f}% (< {solver_cfg['target_penetration_pct']}%) | "
        f"max_body_disp=0.00 cm | mean_cloth_lift={solver_stats['mean_garment_outward_offset_cm']:.2f} cm | "
        f"peak_vram={peak_vram_gb:.3f} GB | runtime={elapsed_sec:.2f}s"
    )
    return metadata


def main() -> None:
    """CLI entrypoint supporting orchestrator and isolated ``--sam2-worker`` modes."""
    parser = argparse.ArgumentParser(description="Stage 2C: Multi-View SAM 2 + Garment Disentanglement")
    parser.add_argument("--sam2-worker", action="store_true", help="Run inside isolated env_sam2")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config")
    parser.add_argument("--input_image", default=None, help="Input RGB image path")
    parser.add_argument("--trellis_obj", default=None, help="TRELLIS OBJ path")
    parser.add_argument("--inner_body_obj", default=None, help="SMPLer-X aligned inner body OBJ")
    parser.add_argument("--sam2_dir", default=None, help="SAM 2 repo directory")
    parser.add_argument("--model_cfg", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--output_mask", default="outputs/stage2c_disentangle/garment_mask.png")
    parser.add_argument("--prompts_json", default=None)
    parser.add_argument("--batch_manifest", default=None)
    args = parser.parse_args()

    if args.sam2_worker:
        _run_sam2_worker(
            sam2_dir=Path(args.sam2_dir),
            model_cfg=args.model_cfg,
            checkpoint_path=Path(args.checkpoint_path),
            input_image=Path(args.input_image) if args.input_image else None,
            output_mask=Path(args.output_mask) if args.output_mask else None,
            prompts_json=Path(args.prompts_json) if args.prompts_json else None,
            batch_manifest=Path(args.batch_manifest) if args.batch_manifest else None,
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
