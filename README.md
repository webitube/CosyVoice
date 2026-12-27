![SVG Banners](https://svg-banners.vercel.app/api?type=origin&text1=CosyVoice🤠&text2=Text-to-Speech%20💖%20Large%20Language%20Model&width=800&height=210)

## 👉🏻 CozyVoice Model 👈🏻

**Fun-CosyVoice 3.0**: [Demos](https://funaudiollm.github.io/cosyvoice3/); [Paper](https://arxiv.org/pdf/2505.17589); [Modelscope](https://www.modelscope.cn/models/FunAudioLLM/Fun-CosyVoice3-0.5B-2512); [Huggingface](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512); [CV3-Eval](https://github.com/FunAudioLLM/CV3-Eval)

**CosyVoice 2.0**: [Demos](https://funaudiollm.github.io/cosyvoice2/); [Paper](https://arxiv.org/pdf/2412.10117); [Modelscope](https://www.modelscope.cn/models/iic/CosyVoice2-0.5B); [HuggingFace](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B)

**CosyVoice 1.0**: [Demos](https://fun-audio-llm.github.io); [Paper](https://funaudiollm.github.io/pdf/CosyVoice_v1.pdf); [Modelscope](https://www.modelscope.cn/models/iic/CosyVoice-300M); [HuggingFace](https://huggingface.co/FunAudioLLM/CosyVoice-300M)

## Highlight🔥

**Fun-CosyVoice 3.0** is an advanced text-to-speech (TTS) system based on large language models (LLM), surpassing its predecessor (CosyVoice 2.0) in content consistency, speaker similarity, and prosody naturalness. It is designed for zero-shot multilingual speech synthesis in the wild.
### Key Features
- **Language Coverage**: Covers 9 common languages (Chinese, English, Japanese, Korean, German, Spanish, French, Italian, Russian), 18+ Chinese dialects/accents (Guangdong, Minnan, Sichuan, Dongbei, Shan3xi, Shan1xi, Shanghai, Tianjin, Shandong, Ningxia, Gansu, etc.) and meanwhile supports both multi-lingual/cross-lingual zero-shot voice cloning.
- **Content Consistency & Naturalness**: Achieves state-of-the-art performance in content consistency, speaker similarity, and prosody naturalness.
- **Pronunciation Inpainting**: Supports pronunciation inpainting of Chinese Pinyin and English CMU phonemes, providing more controllability and thus suitable for production use.
- **Text Normalization**: Supports reading of numbers, special symbols and various text formats without a traditional frontend module.
- **Bi-Streaming**: Support both text-in streaming and audio-out streaming, and achieves latency as low as 150ms while maintaining high-quality audio output.
- **Instruct Support**: Supports various instructions such as languages, dialects, emotions, speed, volume, etc.


## Roadmap

- [x] 2025/12

    - [x] release Fun-CosyVoice3-0.5B-2512 base model, rl model and its training/inference script
    - [x] release Fun-CosyVoice3-0.5B modelscope gradio space

- [x] 2025/08

    - [x] Thanks to the contribution from NVIDIA Yuekai Zhang, add triton trtllm runtime support and cosyvoice2 grpo training support

- [x] 2025/07

    - [x] release Fun-CosyVoice 3.0 eval set

- [x] 2025/05

    - [x] add CosyVoice2-0.5B vllm support

- [x] 2024/12

    - [x] 25hz CosyVoice2-0.5B released

- [x] 2024/09

    - [x] 25hz CosyVoice-300M base model
    - [x] 25hz CosyVoice-300M voice conversion function

- [x] 2024/08

    - [x] Repetition Aware Sampling(RAS) inference for llm stability
    - [x] Streaming inference mode support, including kv cache and sdpa for rtf optimization

- [x] 2024/07

    - [x] Flow matching training support
    - [x] WeTextProcessing support when ttsfrd is not available
    - [x] Fastapi server and client

## Evaluation

| Model | Open-Source | Model Size | test-zh<br>CER (%) ↓ | test-zh<br>SS (%) ↑ | test-en<br>WER (%) ↓ | test-en<br>SS (%) ↑ | test-hard<br>CER (%) ↓ | test-hard<br>SS (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Human | - | - | 1.26 | 75.5 | 2.14 | 73.4 | - | - |
| Seed-TTS | ❌ | - | 1.12 | 79.6 | 2.25 | 76.2 | 7.59 | 77.6 |
| MiniMax-Speech | ❌ | - | 0.83 | 78.3 | 1.65 | 69.2 | - | - |
| F5-TTS | ✅ | 0.3B | 1.52 | 74.1 | 2.00 | 64.7 | 8.67 | 71.3 |
| Spark TTS | ✅ | 0.5B | 1.2 | 66.0 | 1.98 | 57.3 | - | - |
| CosyVoice2 | ✅ | 0.5B | 1.45 | 75.7 | 2.57 | 65.9 | 6.83 | 72.4 |
| FireRedTTS2 | ✅ | 1.5B | 1.14 | 73.2 | 1.95 | 66.5 | - | - |
| Index-TTS2 | ✅ | 1.5B | 1.03 | 76.5 | 2.23 | 70.6 | 7.12 | 75.5 |
| VibeVoice-1.5B | ✅ | 1.5B | 1.16 | 74.4 | 3.04 | 68.9 | - | - |
| VibeVoice-Realtime | ✅ | 0.5B | - | - | 2.05 | 63.3 | - | - |
| HiggsAudio-v2 | ✅ | 3B | 1.50 | 74.0 | 2.44 | 67.7 | - | - |
| VoxCPM | ✅ | 0.5B | 0.93 | 77.2 | 1.85 | 72.9 | 8.87 | 73.0 |
| GLM-TTS | ✅ | 1.5B | 1.03 | 76.1 | - | - | - | - |
| GLM-TTS RL | ✅ | 1.5B | 0.89 | 76.4 | - | - | - | - |
| Fun-CosyVoice3-0.5B-2512 | ✅ | 0.5B | 1.21 | 78.0 | 2.24 | 71.8 | 6.71 | 75.8 |
| Fun-CosyVoice3-0.5B-2512_RL | ✅ | 0.5B | 0.81 | 77.4 | 1.68 | 69.5 | 5.44 | 75.0 |


## Install

### Clone and install

- Clone the repo
    ``` sh
    git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
    # If you failed to clone the submodule due to network failures, please run the following command until success
    cd CosyVoice
    git submodule update --init --recursive
    ```

- Install Conda: please see https://docs.conda.io/en/latest/miniconda.html
- Create Conda env:

    ``` sh
    conda create -n cosyvoice -y python=3.10
    conda activate cosyvoice
    pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host=mirrors.aliyun.com

    # If you encounter sox compatibility issues
    # ubuntu
    sudo apt-get install sox libsox-dev
    # centos
    sudo yum install sox sox-devel
    ```

### Model download

We strongly recommend that you download our pretrained `Fun-CosyVoice3-0.5B` `CosyVoice2-0.5B` `CosyVoice-300M` `CosyVoice-300M-SFT` `CosyVoice-300M-Instruct` model and `CosyVoice-ttsfrd` resource.

``` python
# modelscope SDK model download
from modelscope import snapshot_download
snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='pretrained_models/Fun-CosyVoice3-0.5B')
snapshot_download('iic/CosyVoice2-0.5B', local_dir='pretrained_models/CosyVoice2-0.5B')
snapshot_download('iic/CosyVoice-300M', local_dir='pretrained_models/CosyVoice-300M')
snapshot_download('iic/CosyVoice-300M-SFT', local_dir='pretrained_models/CosyVoice-300M-SFT')
snapshot_download('iic/CosyVoice-300M-Instruct', local_dir='pretrained_models/CosyVoice-300M-Instruct')
snapshot_download('iic/CosyVoice-ttsfrd', local_dir='pretrained_models/CosyVoice-ttsfrd')

# for oversea users, huggingface SDK model download
from huggingface_hub import snapshot_download
snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='pretrained_models/Fun-CosyVoice3-0.5B')
snapshot_download('FunAudioLLM/CosyVoice2-0.5B', local_dir='pretrained_models/CosyVoice2-0.5B')
snapshot_download('FunAudioLLM/CosyVoice-300M', local_dir='pretrained_models/CosyVoice-300M')
snapshot_download('FunAudioLLM/CosyVoice-300M-SFT', local_dir='pretrained_models/CosyVoice-300M-SFT')
snapshot_download('FunAudioLLM/CosyVoice-300M-Instruct', local_dir='pretrained_models/CosyVoice-300M-Instruct')
snapshot_download('FunAudioLLM/CosyVoice-ttsfrd', local_dir='pretrained_models/CosyVoice-ttsfrd')
```

Optionally, you can unzip `ttsfrd` resource and install `ttsfrd` package for better text normalization performance.

Notice that this step is not necessary. If you do not install `ttsfrd` package, we will use wetext by default. The pinned `wetext==0.2.1` bundles its FST models in the wheel, so it does not download models from ModelScope at startup.

``` sh
cd pretrained_models/CosyVoice-ttsfrd/
unzip resource.zip -d .
pip install ttsfrd_dependency-0.1-py3-none-any.whl
pip install ttsfrd-0.4.2-cp310-cp310-linux_x86_64.whl
```

### Basic Usage

We strongly recommend using `Fun-CosyVoice3-0.5B` for better performance.
Follow the code in `example.py` for detailed usage of each model.
```sh
python example.py
```

#### vLLM Usage
CosyVoice2/3 now supports **vLLM 0.11.x+ (V1 engine)** and **vLLM 0.9.0 (legacy)**.
Older vllm version(<0.9.0) do not support CosyVoice inference, and versions in between (e.g., 0.10.x) are not tested.

Notice that `vllm` has a lot of specific requirements. You can create a new env to in case your hardward do not support vllm and old env is corrupted.

``` sh
conda create -n cosyvoice_vllm --clone cosyvoice
conda activate cosyvoice_vllm
# for vllm==0.9.0
pip install vllm==v0.9.0 transformers==4.51.3 numpy==1.26.4 -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host=mirrors.aliyun.com
# for vllm>=0.11.0
pip install vllm==v0.11.0 transformers==4.57.1 numpy==1.26.4 -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host=mirrors.aliyun.com
python vllm_example.py
```

#### Start web demo

You can use our web demo page to get familiar with CosyVoice quickly.

Please see the demo website for details.

``` python
# change iic/CosyVoice-300M-SFT for sft inference, or iic/CosyVoice-300M-Instruct for instruct inference
python3 webui.py --port 50000 --model_dir pretrained_models/CosyVoice-300M
```

#### Voice blending

CosyVoice can blend two reference voices into a new third voice. The web UI exposes
this under the **Voice blend** inference mode: the top prompt audio/text row is
**Voice A**, and the fields in the **Voice B** group are **Voice B**. Three methods
are available.

1. **Embedding interpolation** (best quality and control)

   Extract the 192-dimensional CAM++ speaker embeddings from Voice A and Voice B,
   blend them mathematically, and pass the combined vector to the flow-matching
   decoder and the LLM speaker conditioning. Set the **Voice A weight** slider (for
   example `0.6` means 60% Voice A and 40% Voice B), choose **Linear** or **SLERP**
   interpolation, and choose which voice supplies the prompt speech tokens and
   prompt text:

   - **Voice A / Voice B**: use that voice's prompt tokens, acoustic prompt, and
     prompt text. This keeps the selected voice's pacing and cadence while the
     blended embedding controls timbre.
   - **Cross-lingual**: drop the prompt text and prompt speech tokens from the LLM
     and use Voice A's acoustic prompt. For CosyVoice 3, the required
     `You are a helpful assistant.<|endofprompt|>` prefix is added automatically
     when missing.

   The blended embedding is L2-normalized. If the two embeddings are nearly
   antiparallel and cancel out, the code falls back to Voice A's embedding.

2. **Voice conversion** (two-step blend)

   First synthesize the text with Voice A (using Voice A's prompt audio and prompt
   text, or cross-lingual conditioning when the prompt text is empty), then run
   CosyVoice voice conversion with Voice B as the target prompt. Voice A supplies
   the rhythm, phrasing, and pronunciation; Voice B supplies the timbre. The first
   step is non-streaming because the full intermediate clip is needed; the final
   voice-conversion step can stream.

3. **Audio concatenation** (quickest experiment)

   Stitch the Voice A and Voice B prompt clips into one reference wav with a short
   pause (default `0.3` seconds) and use the combined prompt transcript. CosyVoice
   averages the speaker embedding across the whole reference clip. The concatenated
   prompt audio must stay within the 30-second prompt limit.

For CosyVoice 3, any cross-lingual conditioning path (the **Cross-lingual** prompt
source, or an empty prompt text) automatically prepends the
`You are a helpful assistant.<|endofprompt|>` prefix to the synthesis text when it
is missing.

Once you find a blend you like, generate a clean reference clip and reuse it as a
normal prompt audio for low-latency streaming. For embedding interpolation you can
also save the blended voice as a reusable zero-shot preset:

``` python
import sys
import torchaudio
sys.path.append('third_party/Matcha-TTS')
from cosyvoice.cli.cosyvoice import AutoModel

cosyvoice = AutoModel(model_dir='pretrained_models/Fun-CosyVoice3-0.5B')

# Method 1: embedding interpolation
for i, j in enumerate(cosyvoice.inference_zero_shot_blend(
        '你好。',
        'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
        './asset/zero_shot_prompt.wav',
        './asset/cross_lingual_prompt.wav',
        weight_a=0.6,
        blend_method='slerp',
        prompt_source='a')):
    torchaudio.save('blend_embedding_{}.wav'.format(i), j['tts_speech'], cosyvoice.sample_rate)

# Save the blended embedding as a reusable zero-shot preset
cosyvoice.add_blended_spk(
    'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
    './asset/zero_shot_prompt.wav',
    './asset/cross_lingual_prompt.wav',
    'my_blended_spk',
    weight_a=0.6,
    blend_method='slerp')
cosyvoice.save_spkinfo()

# Method 2: two-step voice conversion blend
for i, j in enumerate(cosyvoice.inference_vc_blend(
        '你好。',
        'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
        './asset/zero_shot_prompt.wav',
        './asset/cross_lingual_prompt.wav')):
    torchaudio.save('blend_vc_{}.wav'.format(i), j['tts_speech'], cosyvoice.sample_rate)

# Method 3: sequential audio concatenation
for i, j in enumerate(cosyvoice.inference_zero_shot_concat(
        '你好。',
        'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
        'You are a helpful assistant.<|endofprompt|>And then later on, fully acquiring that company.',
        './asset/zero_shot_prompt.wav',
        './asset/cross_lingual_prompt.wav',
        pause_sec=0.3)):
    torchaudio.save('blend_concat_{}.wav'.format(i), j['tts_speech'], cosyvoice.sample_rate)
```

The blending helpers live in `cosyvoice/cli/voice_blend.py` (`blend_embeddings`,
`combine_prompt_texts`, `concatenate_audio_files`). The `CosyVoice` class exposes
`extract_spk_embedding`, `blend_spk_embeddings`, `add_blended_spk`,
`inference_zero_shot_blend`, `inference_vc_blend`, and `inference_zero_shot_concat`.

#### Advanced Usage

For advanced users, we have provided training and inference scripts in `examples/libritts`.

#### Build for deployment

Optionally, if you want service deployment,
You can run the following steps.

``` sh
cd runtime/python
docker build -t cosyvoice:v1.0 .
# change iic/CosyVoice-300M to iic/CosyVoice-300M-Instruct if you want to use instruct inference
# for grpc usage
docker run -d --runtime=nvidia -p 50000:50000 cosyvoice:v1.0 /bin/bash -c "cd /opt/CosyVoice/CosyVoice/runtime/python/grpc && python3 server.py --port 50000 --max_conc 4 --model_dir iic/CosyVoice-300M && sleep infinity"
cd grpc && python3 client.py --port 50000 --mode <sft|zero_shot|cross_lingual|instruct>
# for fastapi usage
docker run -d --runtime=nvidia -p 50000:50000 cosyvoice:v1.0 /bin/bash -c "cd /opt/CosyVoice/CosyVoice/runtime/python/fastapi && python3 server.py --port 50000 --model_dir iic/CosyVoice-300M && sleep infinity"
cd fastapi && python3 client.py --port 50000 --mode <sft|zero_shot|cross_lingual|instruct>
```

#### Using Nvidia TensorRT-LLM for deployment

Using TensorRT-LLM to accelerate cosyvoice2 llm could give 4x acceleration comparing with huggingface transformers implementation.
To quick start:

``` sh
cd runtime/triton_trtllm
docker compose up -d
```
For more details, you could check [here](https://github.com/FunAudioLLM/CosyVoice/tree/main/runtime/triton_trtllm)

## Discussion & Communication

You can directly discuss on [Github Issues](https://github.com/FunAudioLLM/CosyVoice/issues).

You can also scan the QR code to join our official Dingding chat group.

<img src="./asset/dingding.png" width="250px">

## Acknowledge

1. We borrowed a lot of code from [FunASR](https://github.com/modelscope/FunASR).
2. We borrowed a lot of code from [FunCodec](https://github.com/modelscope/FunCodec).
3. We borrowed a lot of code from [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS).
4. We borrowed a lot of code from [AcademiCodec](https://github.com/yangdongchao/AcademiCodec).
5. We borrowed a lot of code from [WeNet](https://github.com/wenet-e2e/wenet).

## Citations

``` bibtex
@article{du2024cosyvoice,
  title={Cosyvoice: A scalable multilingual zero-shot text-to-speech synthesizer based on supervised semantic tokens},
  author={Du, Zhihao and Chen, Qian and Zhang, Shiliang and Hu, Kai and Lu, Heng and Yang, Yexin and Hu, Hangrui and Zheng, Siqi and Gu, Yue and Ma, Ziyang and others},
  journal={arXiv preprint arXiv:2407.05407},
  year={2024}
}

@article{du2024cosyvoice,
  title={Cosyvoice 2: Scalable streaming speech synthesis with large language models},
  author={Du, Zhihao and Wang, Yuxuan and Chen, Qian and Shi, Xian and Lv, Xiang and Zhao, Tianyu and Gao, Zhifu and Yang, Yexin and Gao, Changfeng and Wang, Hui and others},
  journal={arXiv preprint arXiv:2412.10117},
  year={2024}
}

@article{du2025cosyvoice,
  title={CosyVoice 3: Towards In-the-wild Speech Generation via Scaling-up and Post-training},
  author={Du, Zhihao and Gao, Changfeng and Wang, Yuxuan and Yu, Fan and Zhao, Tianyu and Wang, Hao and Lv, Xiang and Wang, Hui and Shi, Xian and An, Keyu and others},
  journal={arXiv preprint arXiv:2505.17589},
  year={2025}
}

@inproceedings{lyu2025build,
  title={Build LLM-Based Zero-Shot Streaming TTS System with Cosyvoice},
  author={Lyu, Xiang and Wang, Yuxuan and Zhao, Tianyu and Wang, Hao and Liu, Huadai and Du, Zhihao},
  booktitle={ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1--2},
  year={2025},
  organization={IEEE}
}
```

<!-- qwen-audio-guide:start -->
## Qwen Audio Model Guide

<table>
<thead>
<tr>
<th align="left" scope="col" width="19%">Category</th>
<th align="left" scope="col" width="81%">Model repositories</th>
</tr>
</thead>
<tbody>
<tr>
<th align="left" scope="row">Speech to Text</th>
<td><a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR</a>（<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-Nano</a>、<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-MLT-Nano</a>） · <a href="https://github.com/QwenAudio/SenseVoice">SenseVoice</a></td>
</tr>
<tr>
<th align="left" scope="row">Text to Speech</th>
<td><strong><a href="https://github.com/QwenAudio/CosyVoice">CosyVoice model</a>（<a href="https://github.com/QwenAudio/CosyVoice">Fun-CosyVoice 3.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 2.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 1.0</a>）</strong></td>
</tr>
<tr>
<th align="left" scope="row">Voice conversation</th>
<td><a href="https://github.com/QwenAudio/Fun-Audio-Chat">Fun-Audio-Chat</a></td>
</tr>
<tr>
<th align="left" scope="row">Audio Decisions &amp; Creation</th>
<td><a href="https://github.com/QwenAudio/ThinkSound">ThinkSound</a> · <a href="https://github.com/QwenAudio/FunCineForge">FunCineForge</a> · <a href="https://github.com/QwenAudio/FunMusic">FunMusic</a> · <a href="https://github.com/QwenAudio/OmniAudio">OmniAudio</a></td>
</tr>
</tbody>
</table>

<p><strong>Related tools</strong> · <a href="https://github.com/modelscope/FunASR">FunASR</a> · <a href="https://github.com/modelscope/FunClip">FunClip</a></p>

> [!NOTE]
> **Official commercial API services** — Alongside the open-source models above, the team offers independently developed, closed-source flagship models. Choose an API for speech recognition, speech synthesis, or real-time conversation. <kbd>Paid API · Closed-Source</kbd>
> - **Commercial model series:** Speech recognition: [Qwen-Audio-3.1 ASR series](https://docs.qwencloud.com/developer-guides/speech/speech-to-text-models) · Speech synthesis: [Qwen-Audio-3.1 TTS series](https://docs.qwencloud.com/developer-guides/speech/tts-models) · Real-time conversation: [Qwen-Audio-3.1 Realtime series](https://docs.qwencloud.com/developer-guides/speech/s2s-models)
> - **Paid API & Commercial Apps:** See API pricing and docs on [QwenCloud](https://docs.qwencloud.com/developer-guides/getting-started/model-selection#speech) and [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/models#speech); try commercial apps at [CosyVoice APP, PC, and Studio](https://cosyvoice.net/?lang=en) <kbd>Commercial App</kbd>.
<!-- qwen-audio-guide:end -->

## Disclaimer
The content provided above is for academic purposes only and is intended to demonstrate technical capabilities. Some examples are sourced from the internet. If any content infringes on your rights, please contact us to request its removal.
