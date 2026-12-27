# CosyVoice agent guide

## Project overview

This is the FunAudioLLM CosyVoice repository. The main inference entry points are:

- `webui.py`: Gradio web demo.
- `runtime/python/fastapi/server.py`: HTTP FastAPI service.
- `runtime/python/grpc/server.py`: gRPC service.
- `example.py`: command-line inference examples.

The repository recommends Python 3.10. On Windows, use the Python launcher with `py -3.10`; do not accidentally use the system Python 3.11 or newer installations.

## Environment setup

Run commands from the repository root:

```bat
git submodule update --init --recursive
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install "setuptools==80.9.0" wheel
.venv\Scripts\python.exe -m pip install --no-build-isolation "openai-whisper==20231117"
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
```

The separate Whisper installation avoids an old-build-script incompatibility with newer isolated setuptools versions. The requirements file contains platform markers; Linux-only DeepSpeed, TensorRT, and GPU ONNX packages are intentionally skipped on Windows.

## Models

Use the local snapshots under `pretrained_models`; do not commit them. `download_models.py` downloads all models recommended by `README.md`:

| Local directory | ModelScope repository |
| --- | --- |
| `pretrained_models/Fun-CosyVoice3-0.5B` | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` |
| `pretrained_models/CosyVoice2-0.5B` | `iic/CosyVoice2-0.5B` |
| `pretrained_models/CosyVoice-300M` | `iic/CosyVoice-300M` |
| `pretrained_models/CosyVoice-300M-SFT` | `iic/CosyVoice-300M-SFT` |
| `pretrained_models/CosyVoice-300M-Instruct` | `iic/CosyVoice-300M-Instruct` |
| `pretrained_models/CosyVoice-ttsfrd` | `iic/CosyVoice-ttsfrd` |

Download or resume them with:

```bat
.venv\Scripts\python.exe download_models.py
```

The ttsfrd resource is downloaded, but its bundled Windows-incompatible Linux wheel should not be installed on Windows. The project can fall back to wetext or basic text normalization. `wetext==0.2.1` bundles its FST models in the wheel, so no ModelScope download is needed at startup.

## Running the server

The Windows launcher defaults to FastAPI, CosyVoice 3, and port `50000`:

```bat
start_server.bat
```

Arguments are optional and ordered as `server`, `model_dir`, and `port`:

```bat
start_server.bat fastapi
start_server.bat webui
start_server.bat fastapi pretrained_models\CosyVoice-300M-SFT 50001
```

Equivalent direct commands are:

```bat
.venv\Scripts\python.exe runtime\python\fastapi\server.py --port 50000 --model_dir pretrained_models\Fun-CosyVoice3-0.5B
.venv\Scripts\python.exe webui.py --port 50000 --model_dir pretrained_models\Fun-CosyVoice3-0.5B
```

Both upstream servers bind to `0.0.0.0`. Do not expose them to an untrusted network without access control and TLS.

## Voice blending

The web UI exposes a `Voice blend` inference mode with three methods:

- `Embedding interpolation`: blends the 192-dimensional CAM++ speaker embeddings
  from Voice A and Voice B (linear or SLERP, normalized) and feeds the result to
  the flow decoder and LLM speaker conditioning. The prompt tokens/text can come
  from Voice A, Voice B, or be dropped for cross-lingual conditioning.
- `Voice conversion`: synthesizes with Voice A, then runs voice conversion with
  Voice B as the target prompt.
- `Audio concatenation`: joins the Voice A and Voice B prompt clips with a pause
  and uses the combined prompt transcript.

The reusable helpers live in `cosyvoice/cli/voice_blend.py`. The `CosyVoice` class
provides `extract_spk_embedding`, `blend_spk_embeddings`, `add_blended_spk`,
`inference_zero_shot_blend`, `inference_vc_blend`, and `inference_zero_shot_concat`.
For CosyVoice 3, cross-lingual conditioning automatically prepends the
`You are a helpful assistant.<|endofprompt|>` prefix to the synthesis text when it
is missing.

## Development and validation

- Keep `.venv`, `pretrained_models`, generated audio, and model caches out of commits.
- Preserve the pinned dependency versions unless a compatibility change is explicitly needed.
- Initialize submodules before importing `cosyvoice` directly. Scripts that do not set the Matcha path need `sys.path.append('third_party/Matcha-TTS')`; `webui.py` and the runtime servers already do this.
- Run `.venv\Scripts\python.exe -m pip check` after dependency changes.
- For a model smoke test, load one local model with `AutoModel` and confirm its class and sample rate. Do not load every large model simultaneously.
- The repository CI checks whitespace and runs flake8 with its configured exclusions; follow those checks for Python changes.

## Known limitations

- The Matcha-TTS submodule must be initialized or HyperPyYAML loading fails with `ModuleNotFoundError: No module named 'matcha'`.
- `wetext==0.0.4` fetched its FST models from ModelScope at startup and could fail with HTTP 403 when ModelScope rate-limited the download. The pinned `wetext==0.2.1` bundles the models in the wheel and avoids that download.
- The Windows requirements install CPU `onnxruntime`; PyTorch can still use CUDA when available.
