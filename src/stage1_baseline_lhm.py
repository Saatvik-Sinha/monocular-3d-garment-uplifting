"""Stage 1: Baseline — LHM Monocular Reconstruction Wrapper.

Invokes LHM (3DAIGC/LHM-MINI, low-VRAM T4 mode) inside the isolated ``env_lhm``
Conda environment via subprocess, monitors peak GPU VRAM across the child
process via ``nvidia-smi``, discovers the exported mesh regardless of upstream
extension (Verification Checkpoint), converts it to
``outputs/stage1_lhm/baseline_mesh.obj``, and logs metrics to
``report/results_summary.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.utils_io import (
    DEFAULT_CONFIG_PATH,
    StageProfiler,
    ensure_dir,
    load_config,
    run_with_diagnostics,
    update_results_markdown,
)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
MESH_EXTENSIONS = (".obj", ".ply", ".glb", ".gltf", ".off", ".stl")
MESH_PRIORITY = {".obj": 0, ".ply": 1, ".glb": 2, ".gltf": 3, ".off": 4, ".stl": 5}


class SubprocessVRAMMonitor:
    """Polls ``nvidia-smi`` in a background thread to capture subprocess peak VRAM (GB)."""

    def __init__(self, poll_interval_sec: float = 0.5) -> None:
        self.poll_interval_sec = poll_interval_sec
        self.peak_vram_gb: float = 0.0
        self.samples: int = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _query_used_gb(self) -> Optional[float]:
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode != 0 or not res.stdout.strip():
                return None
            first_line = res.stdout.strip().splitlines()[0].strip()
            used_mib = float(first_line)
            return round(used_mib / 1024.0, 3)
        except Exception:  # noqa: BLE001
            return None

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            used_gb = self._query_used_gb()
            if used_gb is not None:
                self.samples += 1
                if used_gb > self.peak_vram_gb:
                    self.peak_vram_gb = used_gb
            self._stop_event.wait(self.poll_interval_sec)

    def __enter__(self) -> "SubprocessVRAMMonitor":
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return False


def resolve_input_image(
    cfg: Dict[str, Any],
    input_image: Optional[str | Path] = None,
) -> Path:
    """Locate the input RGB image from explicit arg, config default, or data/input/."""
    if input_image is not None:
        candidate = Path(input_image)
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Specified input image not found: {candidate}")

    default_path = Path(cfg["paths"]["default_input_image"])
    if default_path.is_file():
        return default_path.resolve()

    input_dir = Path(cfg["paths"]["input_dir"])
    if input_dir.is_dir():
        for item in sorted(input_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                return item.resolve()

    raise FileNotFoundError(
        f"No input RGB image found in '{input_dir}'. "
        f"Place a full-body RGB image at '{default_path}' before running Stage 1."
    )


def build_isolated_env(conda_root: str | Path, env_name: str) -> Dict[str, str]:
    """Construct subprocess environment variables targeting the isolated Conda env."""
    env_dir = Path(conda_root) / "envs" / env_name
    env_bin = env_dir / "bin"
    if not env_bin.is_dir():
        raise FileNotFoundError(
            f"Isolated Conda environment '{env_name}' not found at '{env_dir}'. "
            "Run the Stage 1 setup block in run_pipeline.ipynb Cell 1 first."
        )

    env = os.environ.copy()
    env["CONDA_PREFIX"] = str(env_dir)
    env["CONDA_DEFAULT_ENV"] = env_name
    env["PATH"] = f"{env_bin}:{env.get('PATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def inspect_inference_mesh_script(lhm_dir: Path) -> Dict[str, Any]:
    """Inspect LHM/inference_mesh.sh to verify positional args without hallucinating flags."""
    script_path = lhm_dir / "inference_mesh.sh"
    if not script_path.is_file():
        raise FileNotFoundError(
            f"Expected LHM entrypoint not found: {script_path}. "
            "Verify LHM was cloned properly."
        )

    text = script_path.read_text(encoding="utf-8", errors="replace")
    uses_arg2 = bool(re.search(r"\$\{?2\b", text))
    return {
        "script_path": str(script_path),
        "uses_arg2": uses_arg2,
        "preview": "\n".join(text.splitlines()[:40]),
    }


def snapshot_mesh_files(search_dirs: Iterable[Path]) -> Dict[Path, float]:
    """Snapshot existing mesh files and mtimes under search_dirs before inference."""
    found: Dict[Path, float] = {}
    for root in search_dirs:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in MESH_EXTENSIONS:
                try:
                    found[path.resolve()] = path.stat().st_mtime
                except OSError:
                    continue
    return found


def discover_exported_mesh(
    search_dirs: Iterable[Path],
    before_snapshot: Dict[Path, float],
    ignore_paths: Optional[Iterable[Path]] = None,
) -> Path:
    """Locate the newly exported LHM mesh after inference_mesh.sh completes."""
    ignored = {p.resolve() for p in (ignore_paths or [])}
    candidates: List[Path] = []

    for root in search_dirs:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in MESH_EXTENSIONS:
                continue
            resolved = path.resolve()
            if resolved in ignored:
                continue
            try:
                stat = resolved.stat()
            except OSError:
                continue
            if stat.st_size == 0:
                continue
            prev_mtime = before_snapshot.get(resolved)
            if prev_mtime is None or stat.st_mtime > prev_mtime + 1e-3:
                candidates.append(resolved)

    if not candidates:
        searched = ", ".join(str(d) for d in search_dirs)
        raise FileNotFoundError(
            f"LHM finished but no new mesh file ({', '.join(MESH_EXTENSIONS)}) "
            f"was detected under: {searched}"
        )

    candidates.sort(
        key=lambda p: (
            MESH_PRIORITY.get(p.suffix.lower(), 99),
            -p.stat().st_mtime,
            -p.stat().st_size,
        )
    )
    return candidates[0]


def convert_to_baseline_obj(
    source_mesh_path: Path,
    target_obj_path: Path,
) -> Dict[str, Any]:
    """Load discovered mesh via trimesh, validate geometry, and export baseline_mesh.obj."""
    import trimesh  # Lazy import so local CPU-only py_compile needs no heavy deps

    ensure_dir(target_obj_path.parent)
    loaded = trimesh.load(str(source_mesh_path), force="mesh")

    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError(f"Loaded scene from {source_mesh_path} contains no geometry.")
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded

    if not hasattr(mesh, "vertices") or len(mesh.vertices) == 0:
        raise ValueError(f"Exported mesh has 0 vertices: {source_mesh_path}")
    if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        raise ValueError(
            f"Exported mesh has 0 faces (point cloud only?): {source_mesh_path}"
        )

    mesh.export(str(target_obj_path))
    extents = [round(float(v), 4) for v in mesh.extents]

    return {
        "source_mesh": str(source_mesh_path),
        "output_mesh": str(target_obj_path.resolve()),
        "num_vertices": int(len(mesh.vertices)),
        "num_faces": int(len(mesh.faces)),
        "is_watertight": bool(mesh.is_watertight),
        "bbox_extents": extents,
    }


def run_stage1_baseline(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    input_image: Optional[str | Path] = None,
    lhm_dir: Optional[str | Path] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute Stage 1 (LHM-MINI baseline) in isolated env_lhm and log results."""
    cfg = load_config(config_path)
    stage_cfg = cfg["stage1_lhm"]
    hw_cfg = cfg["hardware"]

    resolved_input = resolve_input_image(cfg, input_image=input_image)
    resolved_lhm_dir = Path(lhm_dir or stage_cfg["lhm_dir"]).resolve()
    resolved_model = model_name or stage_cfg["model_name"]
    env_name = cfg["environments"]["lhm"]
    conda_root = stage_cfg["conda_root"]

    out_dir = ensure_dir(cfg["paths"]["stage1_lhm"])
    target_obj = Path(stage_cfg["output_mesh"]).resolve()
    metadata_path = Path(stage_cfg["metadata_json"]).resolve()
    log_path = (out_dir / "lhm_run.log").resolve()

    # Stage single input image into a dedicated clean folder for LHM
    staged_dir = ensure_dir(out_dir / "input_staged")
    for old_file in staged_dir.iterdir():
        if old_file.is_file():
            old_file.unlink()
    staged_image = staged_dir / resolved_input.name
    shutil.copy2(resolved_input, staged_image)

    script_info = inspect_inference_mesh_script(resolved_lhm_dir)
    print(f"[Stage 1] Verified entrypoint: {script_info['script_path']}")
    print(f"[Stage 1] Input image: {resolved_input} -> staged at {staged_image}")

    # Pre-create LHM pretrained_models subdirectories expected by LHM's auto-downloader
    # (upstream download_utils.download_file opens target files without mkdir -p).
    for subdir in (
        "dense_sample_points",
        "gagatracker",
        "human_model_files",
        "sam2",
        "sapiens",
        "voxel_grid",
        "huggingface",
    ):
        ensure_dir(resolved_lhm_dir / "pretrained_models" / subdir)

    sub_env = build_isolated_env(conda_root=conda_root, env_name=env_name)
    cmd = ["bash", "./inference_mesh.sh", resolved_model]
    if script_info["uses_arg2"]:
        cmd.append(str(staged_dir.resolve()))

    search_dirs = [resolved_lhm_dir, out_dir.resolve()]
    before_snapshot = snapshot_mesh_files(search_dirs)

    t0 = time.perf_counter()
    with StageProfiler(
        "Stage 1: LHM-MINI Baseline",
        max_vram_gb=float(hw_cfg["max_vram_gb"]),
    ) as prof:
        with SubprocessVRAMMonitor(poll_interval_sec=0.5) as vram_mon:
            print(f"[Stage 1] Running in isolated env '{env_name}': {' '.join(cmd)}")
            with log_path.open("w", encoding="utf-8") as log_handle:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(resolved_lhm_dir),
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
                    f"LHM inference_mesh.sh exited with code {return_code}. "
                    f"See full log at {log_path}"
                )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    elapsed_min = round(elapsed_sec / 60.0, 3)
    peak_vram_gb = max(prof.peak_vram_gb, vram_mon.peak_vram_gb)

    if peak_vram_gb > float(hw_cfg["max_vram_gb"]):
        print(
            f"[Stage 1] WARNING: Subprocess peak VRAM ({peak_vram_gb:.3f} GB) "
            f"exceeded T4 cap ({hw_cfg['max_vram_gb']} GB)."
        )

    exported_mesh = discover_exported_mesh(
        search_dirs=search_dirs,
        before_snapshot=before_snapshot,
        ignore_paths=[target_obj],
    )
    mesh_stats = convert_to_baseline_obj(exported_mesh, target_obj)

    metadata: Dict[str, Any] = {
        "stage": "Stage 1 (LHM-MINI Baseline)",
        "model_name": resolved_model,
        "checkpoint": stage_cfg["checkpoint"],
        "input_image": str(resolved_input),
        "command": cmd,
        "runtime_sec": elapsed_sec,
        "runtime_min": elapsed_min,
        "peak_vram_gb": peak_vram_gb,
        "vram_monitor_samples": vram_mon.samples,
        "log_path": str(log_path),
        "mesh_stats": mesh_stats,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    notes = (
        f"model={resolved_model}; V={mesh_stats['num_vertices']:,}, "
        f"F={mesh_stats['num_faces']:,}; out=outputs/stage1_lhm/baseline_mesh.obj"
    )
    update_results_markdown(
        report_path=cfg["paths"]["results_markdown"],
        stage_name="Stage 1 (LHM-MINI Baseline)",
        status="PASSED",
        peak_vram_gb=peak_vram_gb,
        runtime_sec=elapsed_sec,
        notes=notes,
        ablation_row={
            "variant": "**1. Baseline (LHM-MINI)**",
            "silhouette_iou": "TBD",
            "landmark_err": "TBD",
            "identity_sim": "TBD",
            "penetration_rate": "N/A (single mesh)",
            "peak_vram_gb": f"{peak_vram_gb:.2f}",
            "runtime_min": f"{elapsed_min:.2f}",
        },
    )

    print(
        f"[Stage 1] DONE | mesh={target_obj} | "
        f"V={mesh_stats['num_vertices']:,} F={mesh_stats['num_faces']:,} | "
        f"peak_vram={peak_vram_gb:.3f} GB | runtime={elapsed_sec:.2f}s"
    )
    return metadata


def main() -> None:
    """CLI entrypoint for Stage 1 wrapped in standardized diagnostic reporting."""
    parser = argparse.ArgumentParser(description="Stage 1: LHM-MINI Baseline Runner")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config")
    parser.add_argument("--input_image", default=None, help="Optional explicit RGB image path")
    parser.add_argument("--lhm_dir", default=None, help="Optional LHM checkout directory")
    parser.add_argument("--model_name", default=None, help="Override LHM model name (default: LHM-MINI)")
    args = parser.parse_args()

    res = run_with_diagnostics(
        "Stage 1: LHM-MINI Baseline",
        run_stage1_baseline,
        config_path=args.config,
        input_image=args.input_image,
        lhm_dir=args.lhm_dir,
        model_name=args.model_name,
    )
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
