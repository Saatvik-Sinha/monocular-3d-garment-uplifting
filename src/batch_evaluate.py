"""Batch Evaluation Across All Input Subjects (Resume-Safe).

Runs the full verified Track B pipeline (Stages 1 -> 2A -> 2B -> 2C -> 3)
sequentially over every image in ``data/input/`` (naturally sorted:
subject1.jpg .. subject11.jpg), archives each subject's meshes, metrics, and
5-panel render under ``outputs/batch/<subject_id>/``, and aggregates:
  - ``report/batch_summary.json`` (per-subject + mean/std/min/max)
  - ``report/batch_results_summary.md`` (Aggregate 3-Row Ablation Table +
    Per-Subject Breakdown Table)
  - ``report/batch_ablation_grid.png`` (stacked visual gallery across subjects)

Resume-safe: skips any subject that already has
``outputs/batch/<subject_id>/eval_metrics.json`` unless ``force=True``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.evaluate import run_stage3_evaluation
from src.stage1_baseline_lhm import IMAGE_EXTENSIONS, run_stage1_baseline
from src.stage2a_trellis import run_stage2a_trellis
from src.stage2b_smplerx import run_stage2b_smplerx
from src.stage2c_disentangle import run_stage2c_disentangle
from src.utils_io import (
    DEFAULT_CONFIG_PATH,
    clear_gpu_memory,
    ensure_dir,
    load_config,
    run_with_diagnostics,
)


def _natural_sort_key(path: Path) -> List[Any]:
    """Natural sort key so subject2.jpg comes before subject10.jpg."""
    parts = re.split(r"(\d+)", path.stem.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def list_input_subjects(
    input_dir: str | Path,
    selected_subjects: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> List[Path]:
    """Return naturally sorted input subject images from ``input_dir``."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")

    images = [
        p.resolve()
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    images.sort(key=_natural_sort_key)

    if selected_subjects:
        wanted = {s.strip().lower() for s in selected_subjects}
        images = [p for p in images if p.stem.lower() in wanted or p.name.lower() in wanted]

    if limit is not None and limit > 0:
        images = images[:limit]

    if not images:
        raise FileNotFoundError(f"No matching subject images found in {root}")
    return images


def _archive_subject_outputs(
    cfg: Dict[str, Any],
    subject_dir: Path,
    eval_summary: Dict[str, Any],
) -> None:
    """Copy key stage outputs and evaluation artifacts into ``outputs/batch/<subject_id>/``."""
    meshes_dir = ensure_dir(subject_dir / "meshes")
    artifacts = [
        Path(cfg["stage1_lhm"]["output_mesh"]),
        Path(cfg["stage1_lhm"]["output_mesh"]).with_suffix(".glb"),
        Path(cfg["stage2a_trellis"]["output_obj"]),
        Path(cfg["stage2a_trellis"]["output_glb"]),
        Path(cfg["stage2b_smplerx"]["output_inner_body"]),
        Path(cfg["stage2b_smplerx"]["output_inner_body"]).parent / "trellis_aligned.glb",
        Path(cfg["stage2b_smplerx"]["alignment_transform"]),
        Path(cfg["stage2c_disentangle"]["output_mask"]),
        Path(cfg["stage2c_disentangle"]["output_garment_obj"]),
        Path(cfg["stage2c_disentangle"]["output_garment_obj"]).with_suffix(".glb"),
        Path(cfg["stage2c_disentangle"].get("output_non_garment_obj", "outputs/stage2c_disentangle/non_garment_layer.obj")),
        Path(cfg["stage2c_disentangle"].get("output_non_garment_obj", "outputs/stage2c_disentangle/non_garment_layer.obj")).with_suffix(".glb"),
        Path(cfg["stage2c_disentangle"]["output_inner_body_opt"]),
    ]
    for src in artifacts:
        if src.is_file():
            shutil.copy2(src, meshes_dir / src.name)

    fig_src = Path(eval_summary.get("ablation_figure", "report/ablation_renders.png"))
    if fig_src.is_file():
        shutil.copy2(fig_src, subject_dir / "ablation_renders.png")

    (subject_dir / "eval_metrics.json").write_text(
        json.dumps(eval_summary, indent=2),
        encoding="utf-8",
    )


def _archive_stage_logs(cfg: Dict[str, Any], subject_dir: Path) -> None:
    """Copy per-stage run logs into ``outputs/batch/<subject_id>/logs/`` (even on failure)."""
    logs_dir = ensure_dir(subject_dir / "logs")
    log_candidates = [
        Path(cfg["paths"]["stage1_lhm"]) / "lhm_run.log",
        Path(cfg["paths"]["stage2a_trellis"]) / "trellis_run.log",
        Path(cfg["paths"]["stage2b_smplerx"]) / "smplerx_run.log",
        Path(cfg["paths"]["stage2c_disentangle"]) / "sam2_run.log",
    ]
    for src in log_candidates:
        if src.is_file():
            shutil.copy2(src, logs_dir / src.name)


def _run_single_subject(
    config_path: str | Path,
    image_path: Path,
    subject_dir: Path,
) -> Dict[str, Any]:
    """Execute Stages 1 -> 2A -> 2B -> 2C -> 3 for one subject image."""
    cfg = load_config(config_path)
    print(f"\n{'=' * 72}\n[Batch] Running subject: {image_path.stem} ({image_path.name})\n{'=' * 72}")

    try:
        run_stage1_baseline(config_path=config_path, input_image=image_path)
        clear_gpu_memory()

        run_stage2a_trellis(config_path=config_path, input_image=image_path)
        clear_gpu_memory()

        run_stage2b_smplerx(config_path=config_path, input_image=image_path)
        clear_gpu_memory()

        run_stage2c_disentangle(config_path=config_path, input_image=image_path)
        clear_gpu_memory()

        eval_summary = run_stage3_evaluation(config_path=config_path, input_image=image_path)
        clear_gpu_memory()

        _archive_subject_outputs(cfg=cfg, subject_dir=subject_dir, eval_summary=eval_summary)
        return eval_summary
    finally:
        _archive_stage_logs(cfg=cfg, subject_dir=subject_dir)


def _mean_std(values: Sequence[float]) -> Dict[str, float]:
    """Compute mean, std, min, and max for a sequence of floats."""
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _build_batch_markdown(
    completed: Dict[str, Dict[str, Any]],
    failed: Dict[str, str],
    agg: Dict[str, Any],
) -> str:
    """Generate ``report/batch_results_summary.md`` with Aggregate + Per-Subject tables."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_ok = len(completed)
    n_total = n_ok + len(failed)

    def _fmt(stats: Dict[str, float], fmt: str = ".4f", suffix: str = "") -> str:
        return f"{stats['mean']:{fmt}} +/- {stats['std']:{fmt}}{suffix}"

    lines = [
        "# Batch Evaluation Summary — Monocular 3D Human Uplifting (Track B)",
        "",
        f"- **Updated:** {ts}",
        f"- **Subjects Completed:** {n_ok} / {n_total}",
        f"- **Overall Peak VRAM:** {agg['overall_peak_vram_gb']:.2f} GB (`<= 15.0 GB` T4 cap)",
        f"- **Mean Per-Subject Total Runtime:** {agg['mean_total_runtime_min']:.2f} min (`< 20.0 min` budget)",
        f"- **Mean Track B Penetration Rate:** {agg['v3']['penetration_rate_pct']['mean']:.2f}% "
        f"(max {agg['v3']['penetration_rate_pct']['max']:.2f}%, target `< 1.0%`)",
        "",
        f"## Aggregate 3-Row Ablation Table (Mean +/- Std across N={n_ok} Subjects)",
        "",
        "| Method Variant | Silhouette IoU ↑ | 2D Landmark Err ↓ | Identity Sim ↑ | Penetration Rate ↓ | Peak VRAM (GB) | Runtime (min/subj) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **1. Baseline (LHM-MINI)** | {_fmt(agg['v1']['silhouette_iou'])} | "
            f"{_fmt(agg['v1']['landmark_err'])} | {_fmt(agg['v1']['identity_sim'])} | "
            f"N/A (single mesh) | {agg['v1']['peak_vram_gb']['max']:.2f} | "
            f"{_fmt(agg['v1']['runtime_min'], '.2f')} |"
        ),
        (
            f"| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | {_fmt(agg['v2']['silhouette_iou'])} | "
            f"{_fmt(agg['v2']['landmark_err'])} | {_fmt(agg['v2']['identity_sim'])} | "
            f"{_fmt(agg['v2']['penetration_rate_pct'], '.2f', '%')} | {agg['v2']['peak_vram_gb']['max']:.2f} | "
            f"{_fmt(agg['v2']['runtime_min'], '.2f')} |"
        ),
        (
            f"| **3. Full Track B (Disentangled + SDF Fix)** | {_fmt(agg['v3']['silhouette_iou'])} | "
            f"{_fmt(agg['v3']['landmark_err'])} | {_fmt(agg['v3']['identity_sim'])} | "
            f"**{_fmt(agg['v3']['penetration_rate_pct'], '.2f', '%')}** | {agg['v3']['peak_vram_gb']['max']:.2f} | "
            f"{_fmt(agg['v3']['runtime_min'], '.2f')} |"
        ),
        "",
        "## Per-Subject Breakdown",
        "",
        "| Subject | LHM IoU | Track B IoU | Track B LM Err | Track B ID Sim | Pen Before -> After | Peak VRAM (GB) | Total Min |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for subj_id in sorted(completed.keys(), key=lambda s: _natural_sort_key(Path(s))):
        ev = completed[subj_id]
        v1 = ev["ablation"]["1_baseline_lhm_mini"]
        v2 = ev["ablation"]["2_trellis_smplerx_before_fix"]
        v3 = ev["ablation"]["3_full_track_b_sdf_fix"]
        b = ev["budgets"]
        lines.append(
            f"| {subj_id} | {v1['silhouette_iou']:.4f} | {v3['silhouette_iou']:.4f} | "
            f"{v3['landmark_err']:.4f} | {v3['identity_sim']:.4f} | "
            f"{v2['penetration_rate_pct']:.2f}% -> **{v3['penetration_rate_pct']:.2f}%** | "
            f"{b['peak_overall_vram_gb']:.2f} | {b['total_pipeline_runtime_min']:.2f} |"
        )

    if failed:
        lines.extend(["", "## Failed Subjects", ""])
        for subj_id, err in failed.items():
            lines.append(f"- **{subj_id}:** `{err}`")

    return "\n".join(lines) + "\n"


def _stack_ablation_gallery(batch_root: Path, subject_ids: Sequence[str], out_path: Path) -> Optional[Path]:
    """Stack per-subject ``ablation_renders.png`` panels vertically into one summary gallery."""
    from PIL import Image

    imgs = []
    for sid in subject_ids:
        p = batch_root / sid / "ablation_renders.png"
        if p.is_file():
            imgs.append(Image.open(str(p)).convert("RGB"))
    if not imgs:
        return None

    target_w = min(im.width for im in imgs)
    resized = []
    for im in imgs:
        if im.width != target_w:
            nh = int(round(im.height * (target_w / im.width)))
            im = im.resize((target_w, nh), Image.LANCZOS)
        resized.append(im)

    total_h = sum(im.height for im in resized)
    canvas = Image.new("RGB", (target_w, total_h), (255, 255, 255))
    y = 0
    for im in resized:
        canvas.paste(im, (0, y))
        y += im.height

    ensure_dir(out_path.parent)
    canvas.save(str(out_path))
    return out_path


def run_batch_evaluation(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    subjects: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run resume-safe batch evaluation across all subjects in ``data/input/``."""
    cfg = load_config(config_path)
    images = list_input_subjects(
        input_dir=cfg["paths"]["input_dir"],
        selected_subjects=subjects,
        limit=limit,
    )
    batch_root = ensure_dir(Path(cfg["paths"]["outputs_root"]) / "batch")

    completed: Dict[str, Dict[str, Any]] = {}
    failed: Dict[str, str] = {}

    for idx, img_path in enumerate(images, start=1):
        subj_id = img_path.stem
        subj_dir = ensure_dir(batch_root / subj_id)
        cached_eval = subj_dir / "eval_metrics.json"

        if cached_eval.is_file() and not force:
            print(f"[Batch {idx}/{len(images)}] Skipping already completed subject: {subj_id}")
            completed[subj_id] = json.loads(cached_eval.read_text(encoding="utf-8"))
            continue

        print(f"[Batch {idx}/{len(images)}] Starting {subj_id}...")
        res = run_with_diagnostics(
            f"Batch Subject: {subj_id}",
            _run_single_subject,
            config_path=config_path,
            image_path=img_path,
            subject_dir=subj_dir,
        )
        if res["ok"]:
            completed[subj_id] = res["result"]
        else:
            failed[subj_id] = res["error"]

    if not completed:
        raise RuntimeError(f"All {len(images)} batch subjects failed: {failed}")

    def _collect(variant_key: str, metric_key: str) -> List[float]:
        vals = []
        for ev in completed.values():
            val = ev["ablation"][variant_key].get(metric_key)
            if val is not None:
                vals.append(float(val))
        return vals

    agg: Dict[str, Any] = {
        "v1": {
            "silhouette_iou": _mean_std(_collect("1_baseline_lhm_mini", "silhouette_iou")),
            "landmark_err": _mean_std(_collect("1_baseline_lhm_mini", "landmark_err")),
            "identity_sim": _mean_std(_collect("1_baseline_lhm_mini", "identity_sim")),
            "peak_vram_gb": _mean_std(_collect("1_baseline_lhm_mini", "peak_vram_gb")),
            "runtime_min": _mean_std(_collect("1_baseline_lhm_mini", "runtime_min")),
        },
        "v2": {
            "silhouette_iou": _mean_std(_collect("2_trellis_smplerx_before_fix", "silhouette_iou")),
            "landmark_err": _mean_std(_collect("2_trellis_smplerx_before_fix", "landmark_err")),
            "identity_sim": _mean_std(_collect("2_trellis_smplerx_before_fix", "identity_sim")),
            "penetration_rate_pct": _mean_std(_collect("2_trellis_smplerx_before_fix", "penetration_rate_pct")),
            "peak_vram_gb": _mean_std(_collect("2_trellis_smplerx_before_fix", "peak_vram_gb")),
            "runtime_min": _mean_std(_collect("2_trellis_smplerx_before_fix", "runtime_min")),
        },
        "v3": {
            "silhouette_iou": _mean_std(_collect("3_full_track_b_sdf_fix", "silhouette_iou")),
            "landmark_err": _mean_std(_collect("3_full_track_b_sdf_fix", "landmark_err")),
            "identity_sim": _mean_std(_collect("3_full_track_b_sdf_fix", "identity_sim")),
            "penetration_rate_pct": _mean_std(_collect("3_full_track_b_sdf_fix", "penetration_rate_pct")),
            "peak_vram_gb": _mean_std(_collect("3_full_track_b_sdf_fix", "peak_vram_gb")),
            "runtime_min": _mean_std(_collect("3_full_track_b_sdf_fix", "runtime_min")),
        },
        "overall_peak_vram_gb": max(
            float(ev["budgets"]["peak_overall_vram_gb"]) for ev in completed.values()
        ),
        "mean_total_runtime_min": _mean_std(
            [float(ev["budgets"]["total_pipeline_runtime_min"]) for ev in completed.values()]
        )["mean"],
    }

    sorted_ok_ids = sorted(completed.keys(), key=lambda s: _natural_sort_key(Path(s)))
    gallery_path = _stack_ablation_gallery(
        batch_root=batch_root,
        subject_ids=sorted_ok_ids,
        out_path=Path("report/batch_ablation_grid.png"),
    )

    md_text = _build_batch_markdown(completed=completed, failed=failed, agg=agg)
    md_path = Path("report/batch_results_summary.md")
    ensure_dir(md_path.parent)
    md_path.write_text(md_text, encoding="utf-8")

    summary_payload = {
        "completed_count": len(completed),
        "failed_count": len(failed),
        "completed_subjects": sorted_ok_ids,
        "failed_subjects": failed,
        "aggregate": agg,
        "per_subject": completed,
        "markdown_report": str(md_path.resolve()),
        "gallery_image": str(gallery_path.resolve()) if gallery_path else None,
    }
    json_path = Path("report/batch_summary.json")
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(
        f"\n[Batch] COMPLETE | {len(completed)}/{len(images)} succeeded | "
        f"Mean Pen: {agg['v2']['penetration_rate_pct']['mean']:.2f}% -> "
        f"{agg['v3']['penetration_rate_pct']['mean']:.2f}% (<1.0%) | "
        f"Report: {md_path}"
    )
    return summary_payload


def main() -> None:
    """CLI entrypoint for resume-safe multi-subject batch evaluation."""
    parser = argparse.ArgumentParser(description="Batch Evaluation Across All Input Subjects")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config")
    parser.add_argument("--subjects", nargs="*", default=None, help="Optional subset of subject IDs")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of subjects")
    parser.add_argument("--force", action="store_true", help="Re-run even if already cached")
    args = parser.parse_args()

    res = run_with_diagnostics(
        "Batch Evaluation (All Subjects)",
        run_batch_evaluation,
        config_path=args.config,
        subjects=args.subjects,
        limit=args.limit,
        force=args.force,
    )
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
