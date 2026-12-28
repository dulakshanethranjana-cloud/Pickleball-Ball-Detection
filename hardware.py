"""Hardware detection and automatic execution-device selection (CPU / CUDA).

Design rules (they must never change):
  * CPU is ALWAYS a valid execution path. A GPU is never mandatory.
  * CUDA is used only when PyTorch reports a CUDA build AND a tiny allocation on
    the device succeeds. Merely having a GPU (or a CUDA-enabled torch wheel with
    a broken driver) is not enough.
  * Nothing here downloads or installs GPU drivers or packages. A GPU user must
    install a CUDA-enabled PyTorch build and the NVIDIA driver themselves; see
    docs/DEVICE_COMPATIBILITY.md.
  * Every probe is wrapped: a failing CUDA query degrades to CPU, never to a
    crash. The application stays usable on CPU-only machines.

`resolve_device()` is the single entry point used by the detector factory and
the CLI. All detectors also call `fallback_to_cpu_reason()` semantics through
`DetectorBase._fallback_to_cpu()` when a CUDA error happens at inference time.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Any

AUTO_DEVICE = "auto"
CPU_DEVICE = "cpu"


def _torch_module():
    """Return the torch module or None (torch missing must never be fatal here)."""
    try:
        import torch
        return torch
    except Exception:  # noqa: BLE001 - optional probe
        return None


def _cpu_model_name() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        return platform.processor() or platform.machine() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _ram_total_gb() -> float | None:
    try:
        import psutil
        return round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024 ** 2), 2)
    except Exception:  # noqa: BLE001
        pass
    return None


def _nvidia_smi() -> dict[str, Any]:
    """Best-effort read-only query. Never installs anything, never hangs."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"present": False, "name": None, "driver_version": None}
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=4,
        )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if proc.returncode == 0 and lines:
            first = lines[0].split(",", 1)
            return {"present": True, "name": first[0].strip() if first else None,
                    "driver_version": first[1].strip() if len(first) > 1 else None}
    except Exception as exc:  # noqa: BLE001
        return {"present": True, "name": None, "driver_version": None,
                "error": f"{type(exc).__name__}: {exc}"}
    return {"present": True, "name": None, "driver_version": None}


def cuda_status() -> dict[str, Any]:
    """Return a factual CUDA status dict. Never raises.

    `available` is True only after a real one-element allocation on cuda:0
    succeeds, so a CUDA-enabled torch wheel with a missing/incompatible driver
    correctly reports unavailable instead of failing later mid-run.
    """
    info: dict[str, Any] = {
        "available": False,
        "torch_installed": False,
        "torch_version": None,
        "torch_cuda_build": None,
        "device_count": 0,
        "devices": [],
        "reason": "",
    }
    torch = _torch_module()
    if torch is None:
        info["reason"] = "PyTorch is not installed"
        return info
    info["torch_installed"] = True
    info["torch_version"] = getattr(torch, "__version__", None)
    try:
        info["torch_cuda_build"] = getattr(getattr(torch, "version", None), "cuda", None)
    except Exception:  # noqa: BLE001
        info["torch_cuda_build"] = None
    if not info["torch_cuda_build"]:
        info["reason"] = "PyTorch is a CPU-only build (torch.version.cuda is None)"
        return info
    try:
        if not torch.cuda.is_available():
            info["reason"] = "torch.cuda.is_available() is False (no compatible NVIDIA GPU/driver)"
            return info
        count = int(torch.cuda.device_count())
        info["device_count"] = count
        if count < 1:
            info["reason"] = "torch.cuda.device_count() == 0"
            return info
        for i in range(count):
            try:
                props = torch.cuda.get_device_properties(i)
                info["devices"].append({
                    "index": i,
                    "name": getattr(props, "name", "unknown"),
                    "memory_mb": round(float(getattr(props, "total_memory", 0)) / 1e6, 1),
                    "capability": f"{getattr(props, 'major', '?')}.{getattr(props, 'minor', '?')}",
                })
            except Exception as exc:  # noqa: BLE001
                info["devices"].append({"index": i, "name": "unknown", "error": f"{type(exc).__name__}: {exc}"})
        # Functional probe: catches missing driver / incompatible CUDA runtime / OOM at startup.
        try:
            probe = torch.zeros(1, device="cuda:0")
            _ = float((probe + 1).item())
            if hasattr(torch.cuda, "synchronize"):
                torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            info["available"] = False
            info["reason"] = f"CUDA device probe failed: {type(exc).__name__}: {exc}"
            return info
        info["available"] = True
        info["reason"] = "CUDA available"
        return info
    except Exception as exc:  # noqa: BLE001
        info["available"] = False
        info["reason"] = f"CUDA check failed: {type(exc).__name__}: {exc}"
        return info


def detect_hardware() -> dict[str, Any]:
    """Read-only hardware snapshot used for device selection and reporting."""
    cuda = cuda_status()
    smi = _nvidia_smi()
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "python": platform.python_version(),
        "processor": _cpu_model_name(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": _ram_total_gb(),
        "cuda": cuda,
        "nvidia_smi": smi,
        "recommended_device": "cuda:0" if cuda.get("available") else CPU_DEVICE,
    }


def resolve_device(requested: str | None = None, *, hardware: dict[str, Any] | None = None,
                   allow_fallback: bool = True) -> dict[str, Any]:
    """Resolve a requested device (`auto` / `cpu` / `cuda[:N]`) to a usable one.

    Returns a dict with:
      requested      - the raw requested value
      device         - final torch-style device string ("cpu", "cuda:0", ...)
      accelerator    - "cuda" | "cpu"
      fallback       - True when the request could not be honoured
      reason         - human-readable explanation (printed at startup, saved in summary)
      cuda_available - whether CUDA passed the functional probe
      hardware       - the hardware snapshot (cadence: detect_hardware())

    A GPU is never required: an unavailable/unusable CUDA request falls back to
    CPU (unless allow_fallback=False, which exists only for tests/benchmarking).
    """
    raw = str(AUTO_DEVICE if requested is None or str(requested).strip() == "" else requested).strip()
    key = raw.lower()
    hw = hardware if hardware is not None else detect_hardware()
    cuda = hw.get("cuda") or {}
    cuda_ok = bool(cuda.get("available"))
    out: dict[str, Any] = {
        "requested": raw,
        "device": CPU_DEVICE,
        "accelerator": "cpu",
        "fallback": False,
        "reason": "",
        "cuda_available": cuda_ok,
        "hardware": hw,
    }

    if key in (AUTO_DEVICE, "default"):
        if cuda_ok:
            out.update(device="cuda:0", accelerator="cuda",
                       reason="auto: usable CUDA GPU found -> using GPU")
        else:
            out.update(reason=f"auto: no usable CUDA GPU ({cuda.get('reason', 'unknown')}) -> using CPU")
        return out

    if key == CPU_DEVICE:
        out.update(reason="requested cpu -> using CPU")
        return out

    if key == "cuda" or key.startswith("cuda:"):
        if not cuda_ok:
            if allow_fallback:
                out.update(fallback=True,
                           reason=(f"requested {raw} but CUDA is unavailable "
                                   f"({cuda.get('reason', 'unknown')}) -> falling back to CPU"))
            else:
                out.update(reason=f"requested {raw} but CUDA is unavailable "
                                  f"({cuda.get('reason', 'unknown')})")
            return out
        idx = 0
        if ":" in key:
            try:
                idx = int(key.split(":", 1)[1])
            except ValueError:
                idx = -1
        count = int(cuda.get("device_count", 0))
        if idx < 0 or idx >= count:
            if allow_fallback:
                out.update(fallback=True,
                           reason=(f"requested {raw} but only {count} CUDA device(s) exist "
                                   "-> falling back to CPU"))
            else:
                out.update(reason=f"requested {raw} but only {count} CUDA device(s) exist")
            return out
        out.update(device=f"cuda:{idx}", accelerator="cuda", reason=f"requested {raw} -> using GPU")
        return out

    if allow_fallback:
        out.update(fallback=True,
                   reason=(f"unsupported device {raw!r} (supported: auto, cpu, cuda[:N]) "
                           "-> falling back to CPU"))
    else:
        out.update(reason=f"unsupported device {raw!r} (supported: auto, cpu, cuda[:N])")
    return out


def is_cuda_device(device: Any) -> bool:
    """True only for a torch CUDA device spec."""
    return str(device).strip().lower().startswith("cuda")


def ultralytics_device_arg(device: Any) -> str | int:
    """Convert our device string to what Ultralytics `predict(device=...)` expects."""
    d = str(device).strip().lower()
    if d.startswith("cuda"):
        if ":" in d:
            try:
                return int(d.split(":", 1)[1])
            except ValueError:
                return 0
        return 0
    return "cpu" if d != "mps" else "mps"


def apply_cpu_threads(threads: Any) -> dict[str, Any]:
    """Optional torch CPU thread tuning (0/None = leave PyTorch defaults). Never raises."""
    out: dict[str, Any] = {"requested": threads, "applied": False, "torch_threads": None}
    try:
        n = int(threads or 0)
    except Exception:  # noqa: BLE001
        n = 0
    torch = _torch_module()
    if torch is None:
        return out
    try:
        if n > 0:
            torch.set_num_threads(n)
            out["applied"] = True
        out["torch_threads"] = int(torch.get_num_threads())
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def describe_hardware(hw: dict[str, Any] | None = None) -> str:
    """One-line human summary for `--self-test` and startup logs."""
    hw = hw if hw is not None else detect_hardware()
    cuda = hw.get("cuda") or {}
    cpu = f"{hw.get('processor', 'unknown')} ({hw.get('cpu_count', '?')} threads)"
    ram = hw.get("ram_total_gb")
    ram_s = f"{ram} GB RAM" if ram is not None else "RAM unknown"
    if cuda.get("available"):
        names = ", ".join(d.get("name", "GPU") for d in cuda.get("devices", []) if isinstance(d, dict))
        gpu = f"CUDA available: {names or 'GPU'} (torch {cuda.get('torch_version')}, CUDA {cuda.get('torch_cuda_build')})"
    else:
        gpu = f"CUDA unavailable: {cuda.get('reason', 'unknown')}"
    return f"CPU: {cpu}; {ram_s}; {gpu}; recommended device: {hw.get('recommended_device', 'cpu')}"
