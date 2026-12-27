"""Download the pretrained models recommended by the project README."""

from pathlib import Path

from modelscope import snapshot_download

MODELS = (
    ("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", "Fun-CosyVoice3-0.5B"),
    ("iic/CosyVoice2-0.5B", "CosyVoice2-0.5B"),
    ("iic/CosyVoice-300M", "CosyVoice-300M"),
    ("iic/CosyVoice-300M-SFT", "CosyVoice-300M-SFT"),
    ("iic/CosyVoice-300M-Instruct", "CosyVoice-300M-Instruct"),
    ("iic/CosyVoice-ttsfrd", "CosyVoice-ttsfrd"),
)


def main():
    root = Path(__file__).resolve().parent / "pretrained_models"
    root.mkdir(parents=True, exist_ok=True)
    for repo_id, name in MODELS:
        target = root / name
        print(f"Downloading {repo_id} -> {target}", flush=True)
        snapshot_download(repo_id, local_dir=str(target))


if __name__ == "__main__":
    main()
