# Device compatibility — CPU and NVIDIA CUDA GPU

The application runs on **both** GPU-equipped and CPU-only computers with no
manual code changes. A GPU is an accelerator, never a requirement. This document
describes v2.2.0 (stable release, 2026-12-28). Device selection/fallback logic is
unchanged from v2.1.0; the camera rules are in `docs/CAMERA_SETUP.md`.

## 1. Automatic selection (`detection.device: auto`)

`hardware.py` probes the machine at startup:

1. CPU model / thread count, RAM.
2. Whether PyTorch is installed, its version, and whether it is a CUDA build
   (`torch.version.cuda`).
3. `torch.cuda.is_available()`, the device count/names, and a **real one-element
   allocation on `cuda:0`** (so a CUDA wheel with a missing/incompatible driver
   is correctly reported as unavailable instead of crashing mid-run).
4. `nvidia-smi` (read-only, optional — used for the hardware report only).

Selection rules (`hardware.resolve_device`):

| `detection.device` | CUDA usable | Result |
|---|---|---|
| `auto` (default) | yes | `cuda:0` — GPU acceleration |
| `auto` (default) | no  | `cpu` |
| `cpu` | any | `cpu` (forced) |
| `cuda` / `cuda:N` | yes | that GPU |
| `cuda` / `cuda:N` | no / invalid index | **falls back to `cpu`**, reported, never fatal |
| anything else | any | falls back to `cpu`, reported |

The selected device, the request, and the reason are printed at startup and
written to `summary.json` under `execution`:

```text
 device : cpu  (requested=auto; auto: no usable CUDA GPU (PyTorch is a CPU-only build ...) -> using CPU)
 hardware: CPU: ...; 7.8 GB RAM; CUDA unavailable: ...; recommended device: cpu
 [ok] execution device: cpu  requested=auto  fallback=False  (...)
```

Per-run override (useful for benchmarking or troubleshooting):

```bat
python main.py --config tests\configs\recorded_YOLO26n_OCSORT.yaml --device cpu
python main.py --config tests\configs\recorded_YOLO26n_OCSORT.yaml --device cuda
```

`summary.json` → `execution` records `device`, `accelerator`, `device_requested`,
`fallback`, `reason`, `cuda_available`, and the full `hardware` snapshot; the
detector record (`detection_model`) also carries `device`, `device_requested`,
`device_fallback`, `device_reason`.

## 2. CUDA failures at load time and during inference

**Load time.** A GPU can pass the startup probe and still fail while a detector
loads (out of memory on a large checkpoint, unsupported op, driver reset). In that
case `build_detector()` logs a warning, records the failure in `device_reason`,
rebuilds the detector with `device="cpu"`, and loads on CPU. The run starts with
`fallback=True` instead of exiting.

**Inference time.** If a CUDA error occurs during inference (out of memory, driver
reset, cuBLAS failure, …), the detector:

1. catches the exception,
2. moves its network to CPU,
3. retries the **same frame** on CPU (the temporal frame window is not advanced
   twice), and
4. records `device_fallback: true` with the error in `device_reason` and in
   `summary.json`.

The run continues on CPU instead of exiting or returning an unexplained empty
frame. Subsequent frames stay on CPU for the rest of that run.

## 3. Supported components on CPU

Every component works on CPU with no GPU-only dependency:

| Component | CPU | Notes |
|---|---|---|
| TrackNetV3, TrackNetV4, WASB-SBDT, DEIMv2 | yes | PyTorch CPU build is enough (`torch>=2.0` in `requirements.txt`) |
| YOLO26n, YOLOv8n-ball, YOLO11n-ball (Ultralytics) | yes | `ultralytics>=8.2` in `requirements.txt` |
| Trackers (OC-SORT, ByteTrack, UKF) | yes | NumPy / SciPy only |
| Court detection / calibration / triangulation | yes | OpenCV / NumPy |
| Dashboard | yes | OpenCV |

The five required models were measured on a CPU-only machine (no NVIDIA GPU):
see `docs/PERFORMANCE_REPORT.md`. Detection accuracy does not depend on the
device; thresholds and model inputs are identical on CPU and GPU.

## 4. Low-resource CPU tuning (8 GB RAM / Intel i5 class)

* Weights are loaded once and shared by both camera feeds; only one detector
  instance is held in memory.
* Capture queues are bounded (`deque(maxlen=3)`), so a slow CPU detector never
  builds an unbounded frame backlog.
* `detection.cpu_threads: 0` leaves PyTorch's default thread count. Set e.g.
  `cpu_threads: 4` on a 4-core/4-thread machine to avoid oversubscription, or
  leave `0` on a 10-core i5 where the default is usually best. The per-model
  `threads` key (TrackNetV3 block) still works as before.
* Cache/CPU/memory profiling is reported in `summary.json` (`performance.cpu_percent_mean`,
  `performance.rss_mb_max`).

## 5. Dependencies for GPU use (not installed automatically)

The project **never downloads or installs GPU drivers or GPU packages**. The
application itself installs nothing at runtime.

To enable GPU acceleration on a machine with an NVIDIA GPU:

1. Install a current NVIDIA driver for the GPU/OS from NVIDIA (manual, system-wide).
2. Install a **CUDA-enabled PyTorch build** matching that driver. Choose the
   current wheel for your driver/CUDA version from
   <https://pytorch.org/get-started/locally/> — for example (the `cu124` index is
   only an example and may change over time):

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```

   A CPU-only build is the default alternative and needs nothing extra:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

3. Run normally — `detection.device: auto` selects `cuda:0`. Verify with:

   ```bash
   python main.py --self-test
   ```

No other package changes: the same `requirements.txt` (plus
`requirements-extras.txt` for DEIMv2) works for CPU and GPU machines. Do not
install GPU-only libraries into this project; the code checks CUDA availability
at runtime and degrades to CPU.

## 6. Benchmarking CPU vs GPU separately

When a GPU is available, run the same recorded fixture twice and compare the
`summary.json` / console output (`fps_mean`, `detect_ms_mean`, `cpu_percent_mean`,
`rss_mb_max`):

```bat
python main.py --config tests\configs\recorded_YOLO26n_OCSORT.yaml --no-display --device cpu  --max-frames 200
python main.py --config tests\configs\recorded_YOLO26n_OCSORT.yaml --no-display --device cuda --max-frames 200
```

Use the same config, frame count, and models so the comparison is apples-to-apples.
Accuracy is unchanged by device selection; only throughput differs.

## 7. Verification status in this release (v2.2.0, 2026-12-28)

**Physical NVIDIA GPU validation has NOT been performed.** No NVIDIA GPU was
present on the verification host (a CPU-only Linux sandbox: Intel Xeon 4 threads,
7.76 GB RAM, `torch 2.16.0+cpu`, `torch.cuda.is_available() == False`). Do not
interpret the tests below as a GPU benchmark or as proof of real CUDA execution.

Verified on that CPU-only host:

* Hardware probe reports CUDA unavailable with reason
  `PyTorch is a CPU-only build (torch.version.cuda is None)` and recommends `cpu`.
* `resolve_device("auto")` selects `cpu`; `--device cpu` selects `cpu`;
  `--device cuda` exits 0 with `device=cpu`, `fallback=True`, and a recorded
  reason (never fatal).
* All 7 registered detectors load in dry-run on CPU and the five required models
  run recorded smoke tests on CPU (all exit 0); a synthetic calibrated stereo
  smoke run (12 frames) completes with 11/11 triangulations OK.
* Unit tests 26/26 pass, including `test_device_selection_and_cuda_fallback`
  (simulated CPU/GPU hardware dicts),
  `test_detector_cuda_error_falls_back_to_cpu` (simulated CUDA inference error,
  load-time CUDA error, temporal-window reuse), and the v2.2.0 camera
  classification/selection/phone-stream tests (tests 23–26).
* `summary.json` contains the `execution` block and detector `device*` fields.

Not verified (requires hardware): actual CUDA execution on a physical NVIDIA GPU,
GPU throughput, and CPU-vs-GPU benchmark numbers. The GPU code path uses the same
detector code with `device="cuda:0"` and identical model inputs/thresholds; run
section 6's two commands on a GPU host to produce real measurements.
