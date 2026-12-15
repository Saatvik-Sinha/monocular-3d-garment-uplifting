"""Stage 2A: Diffusion 3D Prior — TRELLIS Wrapper (T4 Adapted).

Invokes ``microsoft/TRELLIS-image-large`` inside the isolated ``trellis`` Conda
environment via subprocess with ``ATTN_BACKEND=xformers`` and
``SPCONV_ALGO=native`` (mandatory on NVIDIA T4 / Turing, no flash-attn),
monitors true subprocess peak GPU VRAM via ``nvidia-smi``, exports
``outputs/stage2a_trellis/trellis_full.glb`` (+ ``sample.ply``), converts to
``outputs/stage2a_trellis/trellis_full.obj`` via ``trimesh``, and logs metrics
to ``report/results_summary.md``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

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


def _run_trellis_worker(
    trellis_dir: Path,
    input_image: Path,
    checkpoint: str,
    output_glb: Path,
    output_ply: Optional[Path],
    seed: int = 1,
    simplify: float = 0.70,
    texture_size: int = 2048,
    attn_backend: str = "xformers",
    spconv_algo: str = "native",
) -> None:
    """Isolated worker executed inside the ``trellis`` Conda environment."""
    os.environ["ATTN_BACKEND"] = attn_backend
    os.environ["SPCONV_ALGO"] = spconv_algo
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if str(trellis_dir) not in sys.path:
        sys.path.insert(0, str(trellis_dir))

    import torch
    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    ensure_dir(output_glb.parent)
    if output_ply is not None:
        ensure_dir(output_ply.parent)

    print(
        f"[TRELLIS Worker] Loading {checkpoint} | ATTN_BACKEND={attn_backend} | "
        f"SPCONV_ALGO={spconv_algo} | torch={torch.__version__} | cuda={torch.cuda.is_available()}"
    )
    image = load_rgb_image_safe(input_image, max_side=1280)

    pipeline = TrellisImageTo3DPipeline.from_pretrained(checkpoint)
    pipeline.cuda()

    print(f"[TRELLIS Worker] Running image-to-3D diffusion on {input_image.name} (seed={seed})...")
    # Use torch.no_grad() (not torch.inference_mode()) so output tensors remain usable
    # by postprocessing_utils.to_glb()'s autograd-based texture baking / rasterizer.
    with torch.no_grad():
        outputs = pipeline.run(image, seed=seed)

    gaussian_obj = (
        outputs["gaussian"][0]
        if isinstance(outputs["gaussian"], (list, tuple))
        else outputs["gaussian"]
    )
    mesh_obj = (
        outputs["mesh"][0]
        if isinstance(outputs["mesh"], (list, tuple))
        else outputs["mesh"]
    )

    if output_ply is not None and hasattr(gaussian_obj, "save_ply"):
        gaussian_obj.save_ply(str(output_ply))
        print(f"[TRELLIS Worker] Saved Gaussian PLY -> {output_ply}")

    # Release diffusion pipeline weights before GPU texture baking to stay <= 15.0 GB on T4
    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[TRELLIS Worker] Baking GLB (simplify={simplify}, texture_size={texture_size})..."
    )
    used_texture_size = texture_size
    try:
        glb = postprocessing_utils.to_glb(
            gaussian_obj,
            mesh_obj,
            simplify=simplify,
            texture_size=texture_size,
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
        if not is_oom or texture_size <= 1024:
            raise
        used_texture_size = 1024
        print(
            f"[TRELLIS Worker] CUDA OOM at texture_size={texture_size}; "
            f"clearing cache and retrying with texture_size={used_texture_size}..."
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        glb = postprocessing_utils.to_glb(
            gaussian_obj,
            mesh_obj,
            simplify=simplify,
            texture_size=used_texture_size,
        )
    glb.export(str(output_glb))
    print(f"[TRELLIS Worker] Exported GLB (texture_size={used_texture_size}) -> {output_glb}")


def convert_glb_to_obj(
    source_glb: Path,
    target_obj: Path,
) -> Dict[str, Any]:
    """Load TRELLIS ``.glb`` via trimesh, validate geometry, and export ``trellis_full.obj``."""
    import trimesh

    if not source_glb.is_file() or source_glb.stat().st_size == 0:
        raise FileNotFoundError(f"Expected non-empty TRELLIS GLB not found: {source_glb}")

    ensure_dir(target_obj.parent)
    loaded = trimesh.load(str(source_glb), force="mesh")

    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError(f"TRELLIS GLB scene contains no geometry: {source_glb}")
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded

    if not hasattr(mesh, "vertices") or len(mesh.vertices) == 0:
        raise ValueError(f"TRELLIS mesh has 0 vertices: {source_glb}")
    if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        raise ValueError(f"TRELLIS mesh has 0 faces: {source_glb}")

    mesh.export(str(target_obj))
    extents = [round(float(v), 4) for v in mesh.extents]

    return {
        "source_glb": str(source_glb.resolve()),
        "output_obj": str(target_obj.resolve()),
        "num_vertices": int(len(mesh.vertices)),
        "num_faces": int(len(mesh.faces)),
        "is_watertight": bool(mesh.is_watertight),
        "bbox_extents": extents,
    }


def run_stage2a_trellis(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_image: Optional[str | Path] = None,
    trellis_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Execute Stage 2A (TRELLIS 3D diffusion prior) in isolated ``trellis`` env."""
    cfg = load_config(config_path)
    stage_cfg = cfg["stage2a_trellis"]
    hw_cfg = cfg["hardware"]

    resolved_input = resolve_input_image(cfg, input_image=input_image)
    resolved_trellis_dir = Path(trellis_dir or stage_cfg["trellis_dir"]).resolve()
    if not resolved_trellis_dir.is_dir():
        raise FileNotFoundError(
            f"TRELLIS repo directory not found: {resolved_trellis_dir}. "
            "Run Cell 2A.2 in run_pipeline.ipynb first."
        )

    env_name = cfg["environments"]["trellis"]
    conda_root = stage_cfg["conda_root"]
    out_dir = ensure_dir(cfg["paths"]["stage2a_trellis"])

    output_glb = Path(stage_cfg["output_glb"]).resolve()
    output_obj = Path(stage_cfg["output_obj"]).resolve()
    output_ply = Path(stage_cfg["output_ply"]).resolve()
    metadata_path = Path(stage_cfg["metadata_json"]).resolve()
    log_path = (out_dir / "trellis_run.log").resolve()

    sub_env = build_isolated_env(conda_root=conda_root, env_name=env_name)
    sub_env["ATTN_BACKEND"] = str(stage_cfg["attn_backend"])
    sub_env["SPCONV_ALGO"] = str(stage_cfg["spconv_algo"])
    sub_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    repo_root = str(Path.cwd().resolve())
    existing_pypath = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{repo_root}:{resolved_trellis_dir}:{existing_pypath}"

    cmd = [
        "python",
        "-m",
        "src.stage2a_trellis",
        "--worker",
        "--trellis_dir",
        str(resolved_trellis_dir),
        "--input_image",
        str(resolved_input),
        "--checkpoint",
        str(stage_cfg["checkpoint"]),
        "--output_glb",
        str(output_glb),
        "--output_ply",
        str(output_ply),
        "--seed",
        str(stage_cfg["seed"]),
        "--simplify",
        str(stage_cfg["simplify"]),
        "--texture_size",
        str(stage_cfg["texture_size"]),
        "--attn_backend",
        str(stage_cfg["attn_backend"]),
        "--spconv_algo",
        str(stage_cfg["spconv_algo"]),
    ]

    t0 = time.perf_counter()
    with StageProfiler(
        "Stage 2A: TRELLIS 3D Prior",
        max_vram_gb=float(hw_cfg["max_vram_gb"]),
    ) as prof:
        with SubprocessVRAMMonitor(poll_interval_sec=0.5) as vram_mon:
            print(f"[Stage 2A] Running in isolated env '{env_name}': {' '.join(cmd)}")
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
                    f"TRELLIS worker exited with code {return_code}. "
                    f"See full log at {log_path}"
                )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    elapsed_min = round(elapsed_sec / 60.0, 3)
    peak_vram_gb = max(prof.peak_vram_gb, vram_mon.peak_vram_gb)

    if peak_vram_gb > float(hw_cfg["max_vram_gb"]):
        print(
            f"[Stage 2A] WARNING: Subprocess peak VRAM ({peak_vram_gb:.3f} GB) "
            f"exceeded T4 cap ({hw_cfg['max_vram_gb']} GB)."
        )

    mesh_stats = convert_glb_to_obj(output_glb, output_obj)

    metadata: Dict[str, Any] = {
        "stage": "Stage 2A (TRELLIS 3D Prior)",
        "checkpoint": stage_cfg["checkpoint"],
        "attn_backend": stage_cfg["attn_backend"],
        "spconv_algo": stage_cfg["spconv_algo"],
        "seed": int(stage_cfg["seed"]),
        "simplify": float(stage_cfg["simplify"]),
        "texture_size": int(stage_cfg["texture_size"]),
        "input_image": str(resolved_input),
        "runtime_sec": elapsed_sec,
        "runtime_min": elapsed_min,
        "peak_vram_gb": peak_vram_gb,
        "vram_monitor_samples": vram_mon.samples,
        "log_path": str(log_path),
        "output_ply": str(output_ply) if output_ply.is_file() else None,
        "mesh_stats": mesh_stats,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    notes = (
        f"ckpt={stage_cfg['checkpoint']}; V={mesh_stats['num_vertices']:,}, "
        f"F={mesh_stats['num_faces']:,}; out=outputs/stage2a_trellis/trellis_full.obj"
    )
    update_results_markdown(
        report_path=cfg["paths"]["results_markdown"],
        stage_name="Stage 2A (TRELLIS 3D Prior)",
        status="PASSED",
        peak_vram_gb=peak_vram_gb,
        runtime_sec=elapsed_sec,
        notes=notes,
    )

    print(
        f"[Stage 2A] DONE | obj={output_obj} | "
        f"V={mesh_stats['num_vertices']:,} F={mesh_stats['num_faces']:,} | "
        f"peak_vram={peak_vram_gb:.3f} GB | runtime={elapsed_sec:.2f}s"
    )
    return metadata


def main() -> None:
    """CLI entrypoint supporting both orchestrator mode and isolated ``--worker`` mode."""
    parser = argparse.ArgumentParser(description="Stage 2A: TRELLIS 3D Prior Runner")
    parser.add_argument("--worker", action="store_true", help="Run inside isolated trellis env")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config")
    parser.add_argument("--input_image", default=None, help="Input RGB image path")
    parser.add_argument("--trellis_dir", default=None, help="TRELLIS checkout directory")
    parser.add_argument("--checkpoint", default="microsoft/TRELLIS-image-large")
    parser.add_argument("--output_glb", default="outputs/stage2a_trellis/trellis_full.glb")
    parser.add_argument("--output_ply", default="outputs/stage2a_trellis/sample.ply")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--simplify", type=float, default=0.70)
    parser.add_argument("--texture_size", type=int, default=2048)
    parser.add_argument("--attn_backend", default="xformers")
    parser.add_argument("--spconv_algo", default="native")
    args = parser.parse_args()

    if args.worker:
        _run_trellis_worker(
            trellis_dir=Path(args.trellis_dir),
            input_image=Path(args.input_image),
            checkpoint=args.checkpoint,
            output_glb=Path(args.output_glb),
            output_ply=Path(args.output_ply) if args.output_ply else None,
            seed=args.seed,
            simplify=args.simplify,
            texture_size=args.texture_size,
            attn_backend=args.attn_backend,
            spconv_algo=args.spconv_algo,
        )
        return

    res = run_with_diagnostics(
        "Stage 2A: TRELLIS 3D Prior",
        run_stage2a_trellis,
        config_path=args.config,
        input_image=args.input_image,
        trellis_dir=args.trellis_dir,
    )
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
