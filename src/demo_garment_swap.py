"""Standalone Virtual Try-On / 3D Garment Swap Demo (Track B Upgrade 7).

Loads a donor subject's disentangled UV-textured ``garment_layer.glb`` and a
target subject's ``inner_body.obj`` + ``non_garment_layer.glb`` from
``outputs/batch/``, aligns the donor garment onto the target body via SMPL-X
torso/hip bounding-box correspondence, drapes it using Upgrade 4's exact
watertight SMPL-X Body-SDF solver (Pen < 0.5%, 0.0 cm body gouging), and
exports a crisp 4-panel studio-shaded showcase figure to
``report/garment_swap_demo.png``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.evaluate import _load_trimesh, render_mesh_orthographic
from src.stage2c_disentangle import solve_sdf_penetration
from src.utils_io import (
    DEFAULT_CONFIG_PATH,
    ensure_dir,
    load_config,
    load_rgb_image_safe,
    run_with_diagnostics,
)


def _discover_batch_subjects(batch_root: Path) -> List[str]:
    """Return sorted subject IDs under ``outputs/batch/`` that have garment + body meshes."""
    if not batch_root.is_dir():
        return []
    ready: List[str] = []
    for sub_dir in sorted(batch_root.iterdir()):
        meshes_dir = sub_dir / "meshes"
        has_garment = (meshes_dir / "garment_layer.glb").is_file() or (
            meshes_dir / "garment_layer.obj"
        ).is_file()
        has_body = (meshes_dir / "inner_body.obj").is_file()
        if sub_dir.is_dir() and has_garment and has_body:
            ready.append(sub_dir.name)
    return ready


def _resolve_input_photo(input_dir: Path, subject_id: str) -> Optional[Path]:
    """Locate original RGB photo in ``data/input/`` matching ``subject_id``."""
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        cand = input_dir / f"{subject_id}{ext}"
        if cand.is_file():
            return cand
    return None


def _torso_hip_stats(body_verts: Any) -> Tuple[Any, Any]:
    """Compute (centroid [3], extents [3]) of the SMPL-X torso+hip region (20%..78% from top)."""
    import numpy as np

    y = body_verts[:, 1]
    y_min, y_max = float(y.min()), float(y.max())
    y_span = max(y_max - y_min, 1e-6)
    v_top = 1.0 - (y - y_min) / y_span
    band = (v_top >= 0.20) & (v_top <= 0.78)
    pts = body_verts[band] if np.any(band) else body_verts
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    extents = np.maximum(pts.max(axis=0) - pts.min(axis=0), 1e-4)
    return center, extents


def align_donor_garment_to_target_body(
    donor_garment_mesh: Any,
    donor_body_mesh: Any,
    target_body_mesh: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Align donor garment onto target SMPL-X body via torso/hip bounding-box correspondence."""
    import numpy as np

    d_body_v = np.asarray(donor_body_mesh.vertices, dtype=np.float64)
    t_body_v = np.asarray(target_body_mesh.vertices, dtype=np.float64)
    g_verts = np.asarray(donor_garment_mesh.vertices, dtype=np.float64).copy()

    d_center, d_ext = _torso_hip_stats(d_body_v)
    t_center, t_ext = _torso_hip_stats(t_body_v)

    # Anisotropic torso/hip scaling clamped to realistic bounds so fabric proportions stay natural
    scale_xyz = np.clip(t_ext / d_ext, 0.78, 1.32)
    # Slightly inflate X/Z by +3% before SDF draping so tight donor clothes clear target hips cleanly
    scale_xyz[0] *= 1.03
    scale_xyz[2] *= 1.03

    aligned_verts = (g_verts - d_center[None, :]) * scale_xyz[None, :] + t_center[None, :]
    aligned_mesh = donor_garment_mesh.copy()
    aligned_mesh.vertices = aligned_verts

    stats = {
        "donor_torso_center": [round(float(x), 4) for x in d_center],
        "target_torso_center": [round(float(x), 4) for x in t_center],
        "scale_xyz": [round(float(x), 4) for x in scale_xyz],
    }
    return aligned_mesh, stats


def _compose_front_back_pair(front_rgb: Any, back_rgb: Any) -> Any:
    """Compose crisp side-by-side 0 deg Front | 180 deg Back panel."""
    import numpy as np
    from PIL import Image, ImageDraw

    h, w = front_rgb.shape[:2]
    crop_w = int(w * 0.74)
    x0 = (w - crop_w) // 2
    x1 = x0 + crop_w

    f_crop = front_rgb[:, x0:x1]
    b_crop = back_rgb[:, x0:x1]
    pair = np.concatenate([f_crop, b_crop], axis=1)

    canvas = Image.fromarray(pair, mode="RGB")
    draw = ImageDraw.Draw(canvas)
    draw.line([(crop_w, 0), (crop_w, h)], fill=(210, 210, 210), width=2)
    draw.text((10, h - 20), "Swapped 0 deg", fill=(45, 45, 45))
    draw.text((crop_w + 10, h - 20), "Swapped 180 deg", fill=(45, 45, 45))
    return np.asarray(canvas, dtype=np.uint8)


def _save_swap_figure(
    out_path: Path,
    donor_id: str,
    target_id: str,
    donor_rgb: Any,
    target_rgb: Any,
    garment_render: Any,
    swapped_pair: Any,
    pen_before: float,
    pen_after: float,
) -> Path:
    """Save 4-panel Virtual Try-On / Garment Swap showcase figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_dir(out_path.parent)
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(17.5, 4.6),
        dpi=150,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.55]},
    )
    panels = [
        (f"1. Donor Subject\n({donor_id})", donor_rgb),
        (f"2. Target Subject\n({target_id})", target_rgb),
        (f"3. Isolated Garment\n(From {donor_id})", garment_render),
        (
            f"4. 3D Swapped Result (0° & 180°)\n(Pen: {pen_before:.1f}% -> {pen_after:.2f}%)",
            swapped_pair,
        ),
    ]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_garment_swap_demo(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    donor: Optional[str] = None,
    target: Optional[str] = None,
    batch_dir: str | Path = "outputs/batch",
    output_figure: str | Path = "report/garment_swap_demo.png",
) -> Dict[str, Any]:
    """Run standalone 3D Garment Swap demo using batch outputs and watertight Body-SDF draping."""
    import numpy as np

    t0 = time.perf_counter()
    cfg = load_config(config_path)
    input_dir = Path(cfg["paths"]["input_dir"]).resolve()
    batch_root = Path(batch_dir).resolve()
    out_dir = ensure_dir("outputs/garment_swap")

    available = _discover_batch_subjects(batch_root)
    if len(available) < 2:
        raise FileNotFoundError(
            f"Need at least 2 completed subjects in {batch_root} for garment swap; "
            f"found {len(available)}: {available}. Run Cell 4.1 batch first."
        )

    donor_id = donor if (donor in available) else ("subject1" if "subject1" in available else available[0])
    if target is not None and target in available and target != donor_id:
        target_id = target
    else:
        preferred_targets = ["subject11", "subject8", "subject5", "subject9", "subject2"]
        target_id = next(
            (t for t in preferred_targets if t in available and t != donor_id),
            next(s for s in available if s != donor_id),
        )

    print(f"[Garment Swap] Donor={donor_id} -> Target={target_id}")

    donor_meshes = batch_root / donor_id / "meshes"
    target_meshes = batch_root / target_id / "meshes"

    donor_garment_path = (
        donor_meshes / "garment_layer.glb"
        if (donor_meshes / "garment_layer.glb").is_file()
        else donor_meshes / "garment_layer.obj"
    )
    donor_body_path = donor_meshes / "inner_body.obj"
    target_body_path = target_meshes / "inner_body.obj"
    target_non_garment_path = (
        target_meshes / "non_garment_layer.glb"
        if (target_meshes / "non_garment_layer.glb").is_file()
        else (
            target_meshes / "non_garment_layer.obj"
            if (target_meshes / "non_garment_layer.obj").is_file()
            else None
        )
    )

    m_donor_garment = _load_trimesh(donor_garment_path)
    m_donor_body = _load_trimesh(donor_body_path)
    m_target_body = _load_trimesh(target_body_path)
    m_target_non_garment = (
        _load_trimesh(target_non_garment_path) if target_non_garment_path is not None else None
    )

    # Step 1: Align donor garment to target SMPL-X torso/hip frame
    aligned_garment, align_stats = align_donor_garment_to_target_body(
        m_donor_garment, m_donor_body, m_target_body
    )
    aligned_garment_obj = out_dir / "aligned_donor_garment.obj"
    aligned_garment_glb = out_dir / "aligned_donor_garment.glb"
    aligned_garment.export(str(aligned_garment_obj))
    aligned_garment.export(str(aligned_garment_glb))

    # Step 2: Watertight SMPL-X Body-SDF draping on target body (Pen < 0.5%, 0.0 cm body gouging)
    swapped_garment_obj = out_dir / "swapped_garment.obj"
    swapped_body_opt = out_dir / "target_body_intact.obj"
    solver_stats = solve_sdf_penetration(
        inner_body_path=target_body_path,
        garment_layer_path=aligned_garment_obj,
        output_inner_body_opt_path=swapped_body_opt,
        output_garment_opt_path=swapped_garment_obj,
        target_penetration_pct=0.5,
        clearance_mm=6.0,
        lambda_lap=0.25,
        max_iters=120,
        step_size=0.45,
    )

    m_swapped_garment = _load_trimesh(swapped_garment_obj.with_suffix(".glb"))

    # Step 3: Render 4-panel showcase with 2x SSAA & studio lighting
    donor_photo = _resolve_input_photo(input_dir, donor_id)
    target_photo = _resolve_input_photo(input_dir, target_id)
    donor_rgb = (
        np.asarray(load_rgb_image_safe(donor_photo, max_side=640))
        if donor_photo is not None
        else render_mesh_orthographic(
            [(m_donor_body, (220, 180, 155)), (m_donor_garment, (95, 160, 220))],
            image_size=(384, 384),
            yaw_deg=0.0,
            canonical_z_front=True,
            ssaa=2,
        )[0]
    )
    target_rgb = (
        np.asarray(load_rgb_image_safe(target_photo, max_side=640))
        if target_photo is not None
        else render_mesh_orthographic(
            [(m_target_body, (220, 180, 155))],
            image_size=(384, 384),
            yaw_deg=0.0,
            canonical_z_front=True,
            ssaa=2,
        )[0]
    )

    r_isolated_garment, _ = render_mesh_orthographic(
        [(m_donor_garment, (95, 160, 220))],
        image_size=(384, 384),
        yaw_deg=0.0,
        flip_up=True,
        canonical_z_front=True,
        ssaa=2,
    )

    composed_layers: List[Tuple[Any, Tuple[int, int, int]]] = [(m_target_body, (220, 180, 155))]
    if m_target_non_garment is not None and len(m_target_non_garment.faces) > 0:
        composed_layers.append((m_target_non_garment, (215, 180, 155)))
    composed_layers.append((m_swapped_garment, (95, 160, 220)))

    r_swap_front, _ = render_mesh_orthographic(
        composed_layers,
        image_size=(384, 384),
        yaw_deg=0.0,
        flip_up=True,
        canonical_z_front=True,
        ssaa=2,
    )
    r_swap_back, _ = render_mesh_orthographic(
        composed_layers,
        image_size=(384, 384),
        yaw_deg=180.0,
        flip_up=True,
        canonical_z_front=True,
        ssaa=2,
    )
    swapped_pair = _compose_front_back_pair(r_swap_front, r_swap_back)

    fig_path = _save_swap_figure(
        out_path=Path(output_figure),
        donor_id=donor_id,
        target_id=target_id,
        donor_rgb=donor_rgb,
        target_rgb=target_rgb,
        garment_render=r_isolated_garment,
        swapped_pair=swapped_pair,
        pen_before=solver_stats["penetration_rate_before_pct"],
        pen_after=solver_stats["penetration_rate_after_pct"],
    )

    elapsed_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "donor": donor_id,
        "target": target_id,
        "alignment": align_stats,
        "penetration_solver": solver_stats,
        "swapped_garment_glb": str(swapped_garment_obj.with_suffix(".glb").resolve()),
        "figure_path": str(fig_path.resolve()),
        "runtime_sec": elapsed_sec,
    }
    (out_dir / "swap_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Garment Swap] DONE ({elapsed_sec:.1f}s) | {donor_id} -> {target_id} | "
        f"Pen: {solver_stats['penetration_rate_before_pct']:.2f}% -> "
        f"{solver_stats['penetration_rate_after_pct']:.2f}% | Figure: {fig_path}"
    )
    return summary


def main() -> None:
    """CLI entrypoint for standalone 3D Garment Swap demo."""
    parser = argparse.ArgumentParser(description="Track B Virtual Try-On / 3D Garment Swap Demo")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config")
    parser.add_argument("--donor", default=None, help="Donor subject ID (default: subject1)")
    parser.add_argument("--target", default=None, help="Target subject ID (default: subject11)")
    parser.add_argument("--batch_dir", default="outputs/batch", help="Completed batch directory")
    parser.add_argument("--output_figure", default="report/garment_swap_demo.png")
    args = parser.parse_args()

    res = run_with_diagnostics(
        "Stage 4.2: Virtual Try-On / 3D Garment Swap Demo",
        run_garment_swap_demo,
        config_path=args.config,
        donor=args.donor,
        target=args.target,
        batch_dir=args.batch_dir,
        output_figure=args.output_figure,
    )
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
