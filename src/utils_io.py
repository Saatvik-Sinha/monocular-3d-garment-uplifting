"""Shared I/O, profiling, markdown reporting, and diagnostic utilities (Stage 0).

All CUDA/PyTorch imports are performed lazily inside functions so this module
remains safe to import and syntax-check on CPU-only development machines.
"""

from __future__ import annotations

import gc
import subprocess
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml

DEFAULT_CONFIG_PATH = "configs/default.yaml"
DEFAULT_RESULTS_PATH = "report/results_summary.md"

_STAGE_LOG_HEADER = (
    "| Stage | Status | Peak VRAM (GB) | Runtime (s) | Key Metrics / Notes | Updated (UTC) |"
)
_STAGE_LOG_SEP = "| :--- | :---: | :---: | :---: | :--- | :---: |"

_ABLATION_HEADER = (
    "| Method Variant | Silhouette IoU ↑ | 2D Landmark Err ↓ | Identity Sim ↑ "
    "| Penetration Rate ↓ | Peak VRAM (GB) | Runtime (min) |"
)
_ABLATION_SEP = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"

_DEFAULT_ABLATION_ROWS = [
    "| **1. Baseline (LHM-MINI)** | TBD | TBD | TBD | N/A (single mesh) | <= 15.0 | TBD |",
    "| **2. TRELLIS + SMPLer-X (Before Penetration Fix)** | TBD | TBD | TBD | TBD | <= 15.0 | TBD |",
    "| **3. Full Track B (Disentangled + SDF Fix)** | TBD | TBD | TBD | < 1.0% | <= 15.0 | < 20.0 total |",
]


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load and return a YAML configuration file as a dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing, returning the Path object."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def _try_import_torch() -> Optional[Any]:
    """Lazily import torch if installed; return None on CPU-only environments."""
    try:
        import torch  # type: ignore

        return torch
    except ImportError:
        return None


def get_gpu_vram_stats() -> Dict[str, Any]:
    """Return current and peak GPU VRAM statistics in GB (CPU-safe fallback)."""
    torch = _try_import_torch()
    if torch is None or not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "device_name": "CPU (no CUDA)",
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "peak_gb": 0.0,
            "total_gb": 0.0,
        }

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    bytes_per_gb = 1024.0 ** 3
    return {
        "cuda_available": True,
        "device_name": props.name,
        "allocated_gb": round(torch.cuda.memory_allocated(idx) / bytes_per_gb, 3),
        "reserved_gb": round(torch.cuda.memory_reserved(idx) / bytes_per_gb, 3),
        "peak_gb": round(torch.cuda.max_memory_allocated(idx) / bytes_per_gb, 3),
        "total_gb": round(props.total_memory / bytes_per_gb, 3),
    }


def clear_gpu_memory() -> None:
    """Trigger Python garbage collection and release cached CUDA memory if available."""
    gc.collect()
    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


class StageProfiler:
    """Context manager logging wall-clock runtime and peak GPU VRAM per stage.

    Resets PyTorch peak memory stats on entry (when CUDA is available), enforces
    a warning check against ``max_vram_gb`` (15.0 GB for T4), and calls
    ``clear_gpu_memory()`` on exit.
    """

    def __init__(
        self,
        stage_name: str,
        max_vram_gb: float = 15.0,
        clear_on_exit: bool = True,
        verbose: bool = True,
    ) -> None:
        self.stage_name = stage_name
        self.max_vram_gb = max_vram_gb
        self.clear_on_exit = clear_on_exit
        self.verbose = verbose

        self._start_time: float = 0.0
        self.elapsed_sec: float = 0.0
        self.elapsed_min: float = 0.0
        self.peak_vram_gb: float = 0.0
        self.device_name: str = "CPU (no CUDA)"
        self.vram_budget_exceeded: bool = False

    def __enter__(self) -> "StageProfiler":
        torch = _try_import_torch()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self.device_name = torch.cuda.get_device_name(torch.cuda.current_device())
        self._start_time = time.perf_counter()
        if self.verbose:
            print(f"[StageProfiler] START {self.stage_name} | device={self.device_name}")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.elapsed_sec = round(time.perf_counter() - self._start_time, 3)
        self.elapsed_min = round(self.elapsed_sec / 60.0, 4)

        stats = get_gpu_vram_stats()
        self.peak_vram_gb = float(stats["peak_gb"])
        self.device_name = str(stats["device_name"])
        self.vram_budget_exceeded = self.peak_vram_gb > self.max_vram_gb

        status = "FAILED" if exc_type is not None else "OK"
        if self.verbose:
            print(
                f"[StageProfiler] END   {self.stage_name} | status={status} | "
                f"runtime={self.elapsed_sec:.3f}s ({self.elapsed_min:.3f}m) | "
                f"peak_vram={self.peak_vram_gb:.3f} GB / {self.max_vram_gb:.1f} GB"
            )
            if self.vram_budget_exceeded:
                print(
                    f"[StageProfiler] WARNING: Peak VRAM ({self.peak_vram_gb:.3f} GB) "
                    f"exceeded T4 budget ({self.max_vram_gb:.1f} GB)!"
                )

        if self.clear_on_exit:
            clear_gpu_memory()
        return False

    def summary_dict(self) -> Dict[str, Any]:
        """Return profiler measurements as a plain dictionary."""
        return {
            "stage_name": self.stage_name,
            "device_name": self.device_name,
            "elapsed_sec": self.elapsed_sec,
            "elapsed_min": self.elapsed_min,
            "peak_vram_gb": self.peak_vram_gb,
            "max_vram_gb": self.max_vram_gb,
            "vram_budget_exceeded": self.vram_budget_exceeded,
        }


def _default_results_template() -> str:
    """Build the initial markdown report template with Stage Log and 3-row Ablation Table."""
    ablation_block = "\n".join([_ABLATION_HEADER, _ABLATION_SEP, *_DEFAULT_ABLATION_ROWS])
    return (
        "# Monocular 3D Human Uplifting (Track B) — Results Summary\n\n"
        "## Stage Execution Log\n\n"
        f"{_STAGE_LOG_HEADER}\n"
        f"{_STAGE_LOG_SEP}\n\n"
        "## Quantitative Ablation Table\n\n"
        f"{ablation_block}\n"
    )


def _upsert_markdown_table_row(
    content: str,
    header_line: str,
    key_prefix: str,
    new_row: str,
) -> str:
    """Insert or replace a row matching ``key_prefix`` inside the table under ``header_line``."""
    lines = content.splitlines()
    try:
        header_idx = lines.index(header_line)
    except ValueError as exc:
        raise ValueError(f"Expected markdown table header not found: {header_line}") from exc

    sep_idx = header_idx + 1
    row_start = sep_idx + 1
    row_end = row_start
    while row_end < len(lines) and lines[row_end].lstrip().startswith("|"):
        row_end += 1

    for idx in range(row_start, row_end):
        if lines[idx].strip().startswith(key_prefix):
            lines[idx] = new_row
            return "\n".join(lines) + "\n"

    lines.insert(row_end, new_row)
    return "\n".join(lines) + "\n"


def update_results_markdown(
    report_path: str | Path = DEFAULT_RESULTS_PATH,
    stage_name: Optional[str] = None,
    status: str = "PASSED",
    peak_vram_gb: float = 0.0,
    runtime_sec: float = 0.0,
    notes: str = "",
    ablation_row: Optional[Dict[str, str]] = None,
) -> Path:
    """Create or update ``report/results_summary.md`` with stage metrics and/or ablation rows.

    Args:
        report_path: Destination markdown path.
        stage_name: Stage label for the Stage Execution Log table (if provided).
        status: Short status label (e.g., ``PASSED``, ``FAILED``).
        peak_vram_gb: Peak GPU memory recorded for the stage in GB.
        runtime_sec: Wall-clock runtime in seconds.
        notes: Concise key metrics or output artifact summary.
        ablation_row: Optional dict with keys ``variant``, ``silhouette_iou``,
            ``landmark_err``, ``identity_sim``, ``penetration_rate``,
            ``peak_vram_gb``, and ``runtime_min`` to update the 3-row ablation table.

    Returns:
        Path to the updated markdown file.
    """
    path = Path(report_path)
    ensure_dir(path.parent)

    if path.exists():
        content = path.read_text(encoding="utf-8")
    else:
        content = _default_results_template()

    if stage_name is not None:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        safe_notes = notes.replace("|", "/").replace("\n", " ").strip() or "-"
        row = (
            f"| {stage_name} | {status} | {peak_vram_gb:.3f} | "
            f"{runtime_sec:.2f} | {safe_notes} | {timestamp} |"
        )
        content = _upsert_markdown_table_row(
            content=content,
            header_line=_STAGE_LOG_HEADER,
            key_prefix=f"| {stage_name} |",
            new_row=row,
        )

    if ablation_row is not None:
        variant = ablation_row["variant"]
        row = (
            f"| {variant} | {ablation_row.get('silhouette_iou', 'TBD')} | "
            f"{ablation_row.get('landmark_err', 'TBD')} | "
            f"{ablation_row.get('identity_sim', 'TBD')} | "
            f"{ablation_row.get('penetration_rate', 'TBD')} | "
            f"{ablation_row.get('peak_vram_gb', 'TBD')} | "
            f"{ablation_row.get('runtime_min', 'TBD')} |"
        )
        content = _upsert_markdown_table_row(
            content=content,
            header_line=_ABLATION_HEADER,
            key_prefix=f"| {variant} |",
            new_row=row,
        )

    path.write_text(content, encoding="utf-8")
    return path


def _extract_failure_location(tb: Any) -> Tuple[str, str, int]:
    """Extract (file_path, function_name, line_number) from the innermost traceback frame."""
    frames = traceback.extract_tb(tb)
    if not frames:
        return ("<unknown>", "<unknown>", -1)
    last = frames[-1]
    return (last.filename, last.name, last.lineno if last.lineno is not None else -1)


def format_diagnostic_block(
    stage_name: str,
    exc: BaseException,
    current_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    """Format a standardized ``=== DIAGNOSTIC BLOCK ===`` string for Colab debugging."""
    file_path, func_name, line_no = _extract_failure_location(exc.__traceback__)
    vram_stats = get_gpu_vram_stats()
    full_tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()

    metrics_payload: Dict[str, Any] = {
        "device": vram_stats["device_name"],
        "allocated_vram_gb": vram_stats["allocated_gb"],
        "peak_vram_gb": vram_stats["peak_gb"],
        "total_vram_gb": vram_stats["total_gb"],
    }
    if current_metrics:
        metrics_payload.update(current_metrics)

    lines = [
        "=== DIAGNOSTIC BLOCK ===",
        f"Stage Name      : {stage_name}",
        f"Exception       : {type(exc).__name__}: {exc}",
        f"File Path       : {file_path}",
        f"Function Name   : {func_name}",
        f"Line Number     : {line_no}",
        f"Current Metrics : {metrics_payload}",
        "Full Traceback  :",
        full_tb,
        "=== END DIAGNOSTIC BLOCK ===",
    ]
    return "\n".join(lines)


def run_with_diagnostics(
    stage_name: str,
    fn: Callable[..., Any],
    *args: Any,
    metrics_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    raise_on_error: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Execute ``fn(*args, **kwargs)`` and print ``=== DIAGNOSTIC BLOCK ===`` on failure.

    Args:
        stage_name: Human-readable stage identifier.
        fn: Callable to execute.
        *args: Positional arguments forwarded to ``fn``.
        metrics_fn: Optional zero-arg callable returning extra metrics if an error occurs.
        raise_on_error: If True, re-raise the caught exception after printing diagnostics.
        **kwargs: Keyword arguments forwarded to ``fn``.

    Returns:
        ``{"ok": True, "result": <return_value>}`` on success, or
        ``{"ok": False, "error": <str>, "diagnostic": <block_str>}`` on error.
    """
    try:
        result = fn(*args, **kwargs)
        return {"ok": True, "result": result}
    except Exception as exc:  # noqa: BLE001 - intentional top-level stage diagnostic boundary
        extra_metrics: Optional[Dict[str, Any]] = None
        if metrics_fn is not None:
            try:
                extra_metrics = metrics_fn()
            except Exception as metrics_exc:  # noqa: BLE001
                extra_metrics = {"metrics_fn_error": str(metrics_exc)}

        block = format_diagnostic_block(stage_name=stage_name, exc=exc, current_metrics=extra_metrics)
        print(block)
        if raise_on_error:
            raise
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "diagnostic": block,
        }


def run_streamed(
    cmd: Sequence[Any],
    cwd: Optional[str | Path] = None,
    env: Optional[Dict[str, str]] = None,
    tail_lines: int = 30,
) -> None:
    """Run a subprocess while streaming stdout/stderr live; raise with tail on error."""
    str_cmd = [str(c) for c in cmd]
    print(f"$ {' '.join(str_cmd)}")
    proc = subprocess.Popen(
        str_cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    tail: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        tail.append(line.rstrip())
        if len(tail) > tail_lines:
            tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(
            f"Command exited with code {rc}: {' '.join(str_cmd)}\n"
            "--- Last output lines ---\n" + "\n".join(tail)
        )


def load_rgb_image_safe(
    image_path: str | Path,
    max_side: Optional[int] = 1280,
) -> Any:
    """Load any RGB image (JPEG, PNG, WebP, or AVIF renamed to .jpg) as a PIL RGB Image.

    Applies EXIF orientation and optionally downscales oversized images so
    max(H, W) <= max_side. Uses system ``ffmpeg`` (preinstalled on Colab) as a
    zero-dependency fallback when Pillow cannot natively decode AVIF/HEIF.
    """
    from PIL import Image, ImageOps

    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input image not found: {src}")

    img: Optional[Any] = None
    pil_err: Optional[Exception] = None
    try:
        with Image.open(str(src)) as opened:
            img = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        pil_err = exc

    if img is None:
        # Fallback 1: transcode AVIF/HEIF/non-standard containers via system ffmpeg
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_png = Path(tmp.name)
        try:
            res = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-frames:v", "1", str(tmp_png)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if res.returncode == 0 and tmp_png.is_file() and tmp_png.stat().st_size > 0:
                with Image.open(str(tmp_png)) as opened:
                    img = opened.convert("RGB")
        except Exception:  # noqa: BLE001
            pass
        finally:
            tmp_png.unlink(missing_ok=True)

    if img is None:
        # Fallback 2: imageio (if it has an AVIF/freeimage plugin)
        try:
            import imageio.v3 as iio

            arr = iio.imread(str(src))
            img = Image.fromarray(arr).convert("RGB")
        except Exception:  # noqa: BLE001
            pass

    if img is None:
        raise RuntimeError(
            f"Unable to decode input image '{src}' (likely AVIF/HEIF without ffmpeg). "
            f"Original PIL error: {pil_err}"
        )

    if max_side is not None and max(img.size) > max_side:
        scale = float(max_side) / float(max(img.size))
        new_w = max(1, int(round(img.width * scale)))
        new_h = max(1, int(round(img.height * scale)))
        img = img.resize((new_w, new_h), Image.LANCZOS)

    return img


def save_sanitized_image(
    image_path: str | Path,
    dst_path: str | Path,
    max_side: Optional[int] = 1280,
    fmt: str = "PNG",
) -> Path:
    """Decode ``image_path`` via ``load_rgb_image_safe`` and save clean RGB image to ``dst_path``."""
    dst = Path(dst_path)
    ensure_dir(dst.parent)
    img = load_rgb_image_safe(image_path, max_side=max_side)
    save_kwargs: Dict[str, Any] = {}
    if fmt.upper() == "JPEG":
        save_kwargs["quality"] = 95
    img.save(str(dst), format=fmt.upper(), **save_kwargs)
    return dst


def free_colab_disk_cache(conda_root: str | Path = "/content/miniconda3") -> float:
    """Purge dead pip/conda/tmp build caches on Colab to prevent overlayfs Errno 5 disk-full.

    Never deletes installed Conda environments or downloaded model checkpoints.
    Returns free disk space on ``/`` in GB.
    """
    import glob
    import shutil
    import subprocess

    for pattern in ("/root/.cache/pip", "/tmp/pip-*", "/tmp/extensions"):
        for path_str in glob.glob(pattern):
            try:
                p = Path(path_str)
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                elif p.is_file():
                    p.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                pass

    conda_bin = Path(conda_root) / "bin" / "conda"
    if conda_bin.is_file():
        subprocess.run(
            [str(conda_bin), "clean", "-a", "-y"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    free_gb = shutil.disk_usage("/").free / (1024 ** 3)
    print(f"[Disk Cache Cleanup] Purged pip/conda/tmp caches | Free disk on /: {free_gb:.1f} GB")
    return round(free_gb, 2)



