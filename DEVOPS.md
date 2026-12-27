# CosyVoice DevOps runbook

## Services and ports

| Service | Entry point | Default port | Protocol |
| --- | --- | --- | --- |
| FastAPI | `runtime/python/fastapi/server.py` | `50000` | HTTP |
| Gradio web UI | `webui.py` | `50000` (override with `--port`) | HTTP |
| gRPC | `runtime/python/grpc/server.py` | `50000` | gRPC |

The Windows `start_server.bat` launcher defaults to FastAPI with `pretrained_models/Fun-CosyVoice3-0.5B`. Its optional arguments are `server`, `model_dir`, and `port`; use `fastapi` or `webui` as the first argument.

## Prerequisites

- Windows with Python 3.10 available through `py -3.10`.
- Git with submodule support.
- Enough disk space for the virtual environment, ModelScope cache, and local model snapshots. The six local snapshots alone occupy approximately 32 GB in this checkout.
- Network access to ModelScope for the initial download.
- CUDA drivers are optional for correctness; the installed PyTorch build is CUDA-enabled and uses CUDA when available.

## Initial setup

From the repository root:

```bat
git submodule update --init --recursive
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install "setuptools==80.9.0" wheel
.venv\Scripts\python.exe -m pip install --no-build-isolation "openai-whisper==20231117"
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe download_models.py
```

The download script is resumable through ModelScope and writes to `pretrained_models`. Model snapshots and `.venv` are ignored by Git. Allow substantial download time and disk space; interrupted downloads can be resumed by rerunning the script.

## Model inventory

| Local path | Contents / use |
| --- | --- |
| `pretrained_models/Fun-CosyVoice3-0.5B` | CosyVoice 3 inference |
| `pretrained_models/CosyVoice2-0.5B` | CosyVoice 2 inference |
| `pretrained_models/CosyVoice-300M` | CosyVoice 1 base inference |
| `pretrained_models/CosyVoice-300M-SFT` | CosyVoice 1 speaker-based inference |
| `pretrained_models/CosyVoice-300M-Instruct` | CosyVoice 1 instruction-based inference |
| `pretrained_models/CosyVoice-ttsfrd` | Optional ttsfrd resources and wheels |

## Start and stop

Start the default FastAPI service:

```bat
start_server.bat
```

Start the web UI instead:

```bat
start_server.bat webui
```

Select another local model and port:

```bat
start_server.bat fastapi pretrained_models\CosyVoice-300M-SFT 50001
```

Stop the foreground process with `Ctrl+C`. If launched from another terminal, stop that terminal's process or use the process supervisor's stop operation. The launcher returns to the repository directory when the Python process exits.

Direct service commands:

```bat
.venv\Scripts\python.exe runtime\python\fastapi\server.py --port 50000 --model_dir pretrained_models\Fun-CosyVoice3-0.5B
.venv\Scripts\python.exe webui.py --port 50000 --model_dir pretrained_models\Fun-CosyVoice3-0.5B
```

The gRPC service can be started from its directory after generating its protobuf files as described by the upstream project:

```bat
.venv\Scripts\python.exe runtime\python\grpc\server.py --port 50000 --max_conc 4 --model_dir pretrained_models\Fun-CosyVoice3-0.5B
```

Do not run multiple services on the same port. FastAPI and Gradio both bind to `0.0.0.0`; use a firewall, authentication, and TLS before any network exposure.

## Health checks

After the model has loaded and the service is listening:

```bat
curl http://127.0.0.1:50000/docs
curl -I http://127.0.0.1:50000
```

The first URL is FastAPI's documentation endpoint. The second checks the Gradio web UI. A connection failure during startup usually means the model is still loading or a required file is missing; inspect the foreground log.

## Deployment notes

- Keep model directories on persistent storage and back them up separately from source code.
- Use a process supervisor for unattended service operation; do not rely on a double-clicked batch file for production availability.
- The upstream README also documents Linux Docker deployment under `runtime/python`. That flow was not tested on this Windows host.
- Do not store credentials in `start_server.bat` or documentation. No API key is required for the public ModelScope downloads used here.

## Troubleshooting

### `ModuleNotFoundError: No module named 'matcha'`

Run `git submodule update --init --recursive`. Direct Python scripts must also add `third_party/Matcha-TTS` to `sys.path`; the provided server scripts do this automatically.

### Whisper build fails with missing `pkg_resources`

Use the setuptools pin and `--no-build-isolation` Whisper installation shown above, then rerun the full requirements install.

### `no frontend is available` / wetext HTTP 403

`wetext==0.0.4` downloaded its FST models from ModelScope at startup and could fail with HTTP 403 when ModelScope rate-limited the request. The pinned `wetext==0.2.1` bundles the models in the wheel, so reinstall the requirements to pick it up:

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If wetext still cannot load, CosyVoice falls back to basic text normalization. The downloaded ttsfrd resource is optional, and its bundled wheel is Linux-only; do not force that wheel onto Windows.

### CUDA or ONNX provider warnings

PyTorch reports CUDA availability independently of ONNX Runtime. The Windows requirements install CPU ONNX Runtime, so ONNX CPU-provider warnings are expected unless a compatible GPU ONNX runtime is installed separately.

## Validation performed for this checkout

- Python 3.10 virtual environment created at `.venv`.
- `pip check` reports no broken requirements.
- All six recommended snapshot directories were downloaded and their required files checked.
- Matcha-TTS submodule initialized.
- CosyVoice 3 loaded successfully with `AutoModel` (sample rate `24000`).
- FastAPI started on port `50001`, `/docs` returned HTTP `200`, and the test process was terminated.
- A full speech synthesis request was not exercised during setup.
