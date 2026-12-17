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
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.utils_io import (
    DEFAULT_CONFIG_PATH,
    StageProfiler,
    ensure_dir,
    load_config,
    run_with_diagnostics,
    save_sanitized_image,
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
    env["PIP_NO_CACHE_DIR"] = "1"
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


def _extract_3dgs_rgb_colors(ply_path: Path) -> Optional[Tuple[Any, Any]]:
    """Directly parse (xyz, rgb_uint8) from a 3DGS binary_little_endian or ASCII PLY.

    Reads the PLY header and extracts 0th-order spherical harmonics (f_dc_0..2)
    or (red, green, blue) directly with NumPy—immune to trimesh metadata stripping.
    """
    import numpy as np

    ply_type_map = {
        "char": "i1", "int8": "i1",
        "uchar": "u1", "uint8": "u1",
        "short": "i2", "int16": "i2",
        "ushort": "u2", "uint16": "u2",
        "int": "i4", "int32": "i4",
        "uint": "u4", "uint32": "u4",
        "float": "f4", "float32": "f4",
        "double": "f8", "float64": "f8",
    }

    try:
        fmt = None
        num_verts = 0
        in_vertex = False
        props: List[Tuple[str, str]] = []
        with ply_path.open("rb") as fh:
            while True:
                raw_line = fh.readline()
                if not raw_line:
                    return None
                line = raw_line.decode("ascii", errors="ignore").strip()
                if line.startswith("format "):
                    fmt = line.split()[1]
                elif line.startswith("element "):
                    parts = line.split()
                    in_vertex = len(parts) >= 3 and parts[1] == "vertex"
                    if in_vertex:
                        num_verts = int(parts[2])
                elif line.startswith("property ") and in_vertex:
                    parts = line.split()
                    if len(parts) == 3 and parts[1] in ply_type_map:
                        props.append((parts[2], ply_type_map[parts[1]]))
                elif line == "end_header":
                    break

            if num_verts <= 0 or not props:
                return None

            if fmt == "binary_little_endian":
                dt = np.dtype([(name, "<" + code) for name, code in props])
                vdata = np.frombuffer(fh.read(num_verts * dt.itemsize), dtype=dt, count=num_verts)
            elif fmt == "ascii":
                arr = np.loadtxt(fh, max_rows=num_verts)
                if arr.ndim == 1:
                    arr = arr[None, :]
                dt = np.dtype([(name, "f8") for name, _ in props])
                vdata = np.zeros(len(arr), dtype=dt)
                for idx, (name, _) in enumerate(props):
                    vdata[name] = arr[:, idx]
            else:
                return None

        names = set(vdata.dtype.names or ())
        if not {"x", "y", "z"}.issubset(names):
            return None
        pts = np.column_stack([vdata["x"], vdata["y"], vdata["z"]]).astype(np.float64)

        if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
            c0 = 0.28209479177387814
            dc = np.column_stack([vdata["f_dc_0"], vdata["f_dc_1"], vdata["f_dc_2"]]).astype(np.float64)
            rgb = np.clip(0.5 + c0 * dc, 0.0, 1.0)
            return pts, (rgb * 255.0).astype(np.uint8)
        if {"red", "green", "blue"}.issubset(names):
            rgb = np.column_stack([vdata["red"], vdata["green"], vdata["blue"]]).astype(np.float64)
            if rgb.max() <= 1.0:
                rgb *= 255.0
            return pts, np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    except Exception:  # noqa: BLE001
        return None
    return None


def _pointcloud_to_mesh(
    points: Any,
    grid_res: int = 96,
    point_colors: Optional[Any] = None,
) -> Any:
    """Reconstruct a triangle surface mesh from a 3DGS point cloud (N, 3) with optional RGB colors."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=np.float64)
    finite_mask = np.isfinite(pts).all(axis=1)
    pts = pts[finite_mask]
    cols = np.asarray(point_colors, dtype=np.uint8)[finite_mask] if point_colors is not None else None
    if len(pts) < 4:
        raise ValueError(f"Point cloud has too few finite points ({len(pts)}) for meshing.")

    # Trim extreme far-field outliers (> 99.5th percentile from median)
    center = np.median(pts, axis=0)
    dists_center = np.linalg.norm(pts - center, axis=1)
    cutoff = np.percentile(dists_center, 99.5)
    inlier_mask = dists_center <= max(cutoff, 1e-4)
    if int(inlier_mask.sum()) >= 100:
        pts = pts[inlier_mask]
        if cols is not None:
            cols = cols[inlier_mask]

    tree = cKDTree(pts)
    nn_dists, _ = tree.query(pts, k=min(8, len(pts)))
    median_nn = float(np.median(nn_dists[:, -1])) if nn_dists.ndim == 2 else 0.01

    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-4)
    max_span = float(span.max())
    pad = 0.06 * max_span
    origin = bmin - pad
    extent = span + 2.0 * pad
    step = float(extent.max()) / float(grid_res - 1)
    shape = np.maximum(np.ceil(extent / step).astype(int) + 1, 8)

    try:
        from skimage.measure import marching_cubes

        xs = origin[0] + np.arange(shape[0]) * step
        ys = origin[1] + np.arange(shape[1]) * step
        zs = origin[2] + np.arange(shape[2]) * step
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        # Query unsigned distance field in chunks to keep RAM low
        udf = np.empty(len(grid_pts), dtype=np.float32)
        chunk = 250_000
        for start in range(0, len(grid_pts), chunk):
            d, _ = tree.query(grid_pts[start : start + chunk], workers=-1)
            udf[start : start + chunk] = d.astype(np.float32)
        udf_grid = udf.reshape(tuple(shape))

        iso = max(1.35 * step, 1.6 * median_nn)
        verts_idx, faces, _, _ = marching_cubes(udf_grid, level=iso)
        verts_world = origin + verts_idx * step
        mesh = trimesh.Trimesh(vertices=verts_world, faces=faces, process=True)
    except ImportError:
        # Pure-trimesh fallback if scikit-image is unavailable
        pitch = max(step, 1.5 * median_nn)
        coords = np.round((pts - origin) / pitch).astype(int)
        coords = np.unique(coords, axis=0)
        grid = np.zeros(coords.max(axis=0) + 1, dtype=bool)
        grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        vg = trimesh.voxel.VoxelGrid(
            encoding=grid,
            transform=trimesh.transformations.scale_and_translate(scale=pitch, translate=origin),
        )
        mesh = vg.as_boxes()

    # Transfer nearest-neighbor 3DGS RGB colors to reconstructed mesh vertices
    if cols is not None and len(cols) == len(pts) and len(mesh.vertices) > 0:
        _, nn_idx = tree.query(np.asarray(mesh.vertices, dtype=np.float64), workers=-1)
        rgba = np.hstack([cols[nn_idx], np.full((len(mesh.vertices), 1), 255, dtype=np.uint8)])
        mesh.visual.vertex_colors = rgba
    return mesh


def convert_to_baseline_obj(
    source_mesh_path: Path,
    target_obj_path: Path,
) -> Dict[str, Any]:
    """Load discovered LHM mesh or 3DGS PLY via trimesh and export baseline_mesh.obj (+ .glb with RGB)."""
    import trimesh  # Lazy import so local CPU-only py_compile needs no heavy deps

    ensure_dir(target_obj_path.parent)
    loaded = trimesh.load(str(source_mesh_path), process=False)

    source_type = "triangle_mesh"
    raw_pointcloud_points: Optional[int] = None
    preserved_ply: Optional[str] = None
    has_vertex_colors = False

    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError(f"Loaded scene from {source_mesh_path} contains no geometry.")
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded

    has_faces = hasattr(mesh, "faces") and mesh.faces is not None and len(mesh.faces) > 0
    has_verts = hasattr(mesh, "vertices") and mesh.vertices is not None and len(mesh.vertices) > 0

    if not has_verts:
        raise ValueError(f"Exported geometry has 0 vertices: {source_mesh_path}")

    if not has_faces:
        # LHM inference_mesh.sh exports a 3D Gaussian Splatting .ply point cloud;
        # preserve raw .ply, extract SH DC RGB colors, and reconstruct a colored triangle mesh.
        source_type = "3dgs_pointcloud_reconstructed"
        raw_pointcloud_points = int(len(mesh.vertices))
        ply_copy = target_obj_path.parent / "baseline_gaussians.ply"
        shutil.copy2(source_mesh_path, ply_copy)
        preserved_ply = str(ply_copy.resolve())
        rgb_info = _extract_3dgs_rgb_colors(source_mesh_path)
        point_colors = rgb_info[1] if rgb_info is not None else None
        has_vertex_colors = point_colors is not None
        print(
            f"[Stage 1] Discovered 3DGS point cloud ({raw_pointcloud_points:,} points, "
            f"rgb_colors={has_vertex_colors}). Saved raw PLY -> {ply_copy} and reconstructing mesh..."
        )
        mesh = _pointcloud_to_mesh(mesh.vertices, point_colors=point_colors)

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(
            f"Reconstructed baseline mesh is empty (V={len(mesh.vertices)}, F={len(mesh.faces)})."
        )

    mesh.export(str(target_obj_path))
    glb_path = target_obj_path.with_suffix(".glb")
    mesh.export(str(glb_path))
    # Persist vertex RGB colors cleanly as .npy so evaluate.py always gets exact 3DGS colors
    vc = getattr(getattr(mesh, "visual", None), "vertex_colors", None)
    colors_npy = target_obj_path.parent / "baseline_mesh_colors.npy"
    if vc is not None and len(vc) == len(mesh.vertices):
        import numpy as np

        np.save(str(colors_npy), np.asarray(vc[:, :3], dtype=np.uint8))
    elif colors_npy.is_file():
        colors_npy.unlink()
    extents = [round(float(v), 4) for v in mesh.extents]

    return {
        "source_mesh": str(source_mesh_path),
        "source_type": source_type,
        "preserved_gaussians_ply": preserved_ply,
        "raw_pointcloud_points": raw_pointcloud_points,
        "has_vertex_colors": bool(has_vertex_colors),
        "output_mesh": str(target_obj_path.resolve()),
        "output_glb": str(glb_path.resolve()),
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

    # Stage single input image as a sanitized standard RGB PNG (decodes AVIF/WebP/EXIF
    # and caps max side <= 1280px so LHM/BiRefNet never crashes on AVIF or 4K inputs).
    staged_dir = ensure_dir(out_dir / "input_staged")
    for old_file in staged_dir.iterdir():
        if old_file.is_file():
            old_file.unlink()
    staged_image = save_sanitized_image(
        resolved_input,
        staged_dir / f"{resolved_input.stem}.png",
        max_side=1280,
        fmt="PNG",
    )
    per_subject_log = (out_dir / f"lhm_run_{resolved_input.stem}.log").resolve()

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
            try:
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
            finally:
                if log_path.is_file():
                    shutil.copy2(log_path, per_subject_log)

            if return_code != 0:
                raise RuntimeError(
                    f"LHM inference_mesh.sh exited with code {return_code}. "
                    f"See full log at {per_subject_log}"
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
