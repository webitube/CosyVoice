# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Liu Yue)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import os
import random
import sys

import gradio as gr
import librosa
import numpy as np
import torch
import torchaudio
from gradio import networking as gradio_networking
from gradio.themes.utils.fonts import LocalFont

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append("{}/third_party/Matcha-TTS".format(ROOT_DIR))
from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.common import set_all_random_seed
from cosyvoice.utils.file_utils import logging

inference_mode_list = [
    "Pre-trained voice",
    "3s quick clone",
    "Cross-lingual clone",
    "Natural language control",
    "Voice blend",
]
instruct_dict = {
    "Pre-trained voice": "1. Select a pre-trained voice\n2. Click the generate audio button",
    "3s quick clone": "1. Select a prompt audio file or record prompt audio, note it should not exceed 30s; "
    "if both are provided, the prompt audio file takes priority\n2. Enter the prompt text\n3. Click the generate audio button",
    "Cross-lingual clone": "1. Select a prompt audio file or record prompt audio, note it should not exceed 30s; "
    "if both are provided, the prompt audio file takes priority\n2. Click the generate audio button",
    "Natural language control": "1. Select a pre-trained voice\n2. Enter the instruct text\n3. Click the generate audio button",
    "Voice blend": "1. Provide prompt audio for Voice A (top row) and Voice B (Voice B row)\n"
    "2. Enter prompt text for Voice A and Voice B as needed\n"
    "3. Choose a blend method and adjust its options\n"
    "4. Click the generate audio button\n"
    "Note: for CosyVoice 3, the 'You are a helpful assistant.<|endofprompt|>' prefix "
    "is added automatically for cross-lingual conditioning when missing",
}
stream_mode_list = [("No", False), ("Yes", True)]
blend_method_list = [
    "Embedding interpolation",
    "Voice conversion",
    "Audio concatenation",
]
blend_interp_method_list = [("Linear", "linear"), ("SLERP", "slerp")]
blend_prompt_source_list = [
    ("Voice A (prompt tokens + text)", "a"),
    ("Voice B (prompt tokens + text)", "b"),
    ("Cross-lingual (no prompt tokens)", "cross_lingual"),
]
spk_label_map = {
    "中文女": "Chinese Female",
    "中文男": "Chinese Male",
    "日语男": "Japanese Male",
    "粤语女": "Cantonese Female",
    "英文女": "English Female",
    "英文男": "English Male",
    "韩语女": "Korean Female",
}
max_val = 0.8

# Gradio 5.4.0's default theme treats system font names as local font files,
# which causes 404 requests for ui-sans-serif/system-ui woff2 files.
theme = gr.themes.Default(
    font=(
        LocalFont("IBM Plex Sans"),
        gr.themes.Font("ui-sans-serif"),
        gr.themes.Font("system-ui"),
        gr.themes.Font("sans-serif"),
    ),
    font_mono=(
        LocalFont("IBM Plex Mono"),
        gr.themes.Font("ui-monospace"),
        gr.themes.Font("Consolas"),
        gr.themes.Font("monospace"),
    ),
)


def get_spk_choices(spks):
    return [(spk_label_map.get(spk, spk), spk) for spk in spks]


def generate_seed():
    seed = random.randint(1, 100000000)
    return {"__type__": "update", "value": seed}


def change_instruction(mode_checkbox_group):
    return instruct_dict[mode_checkbox_group]


def update_blend_visibility(mode_checkbox_group, blend_method):
    is_blend = mode_checkbox_group == "Voice blend"
    return (
        gr.update(visible=is_blend),
        gr.update(visible=is_blend),
        gr.update(visible=is_blend and blend_method == "Embedding interpolation"),
        gr.update(visible=is_blend and blend_method == "Audio concatenation"),
    )


def generate_audio(
    tts_text,
    mode_checkbox_group,
    sft_dropdown,
    prompt_text,
    prompt_wav_upload,
    prompt_wav_record,
    instruct_text,
    seed,
    stream,
    speed,
    prompt_text_b,
    prompt_wav_upload_b,
    prompt_wav_record_b,
    blend_method,
    blend_weight,
    blend_interp_method,
    blend_prompt_source,
    blend_pause,
):
    if prompt_wav_upload is not None:
        prompt_wav = prompt_wav_upload
    elif prompt_wav_record is not None:
        prompt_wav = prompt_wav_record
    else:
        prompt_wav = None
    # if instruct mode, please make sure that model is iic/CosyVoice-300M-Instruct and not cross_lingual mode
    if mode_checkbox_group in ["Natural language control"]:
        if instruct_text == "":
            gr.Warning(
                "You are using natural language control mode, please enter the instruct text"
            )
            yield (cosyvoice.sample_rate, default_data)
        if prompt_wav is not None or prompt_text != "":
            gr.Info(
                "You are using natural language control mode, prompt audio/prompt text will be ignored"
            )
    # if cross_lingual mode, please make sure that model is iic/CosyVoice-300M and tts_text prompt_text are different language
    if mode_checkbox_group in ["Cross-lingual clone"]:
        if instruct_text != "":
            gr.Info(
                "You are using cross-lingual clone mode, instruct text will be ignored"
            )
        if prompt_wav is None:
            gr.Warning(
                "You are using cross-lingual clone mode, please provide prompt audio"
            )
            yield (cosyvoice.sample_rate, default_data)
        gr.Info(
            "You are using cross-lingual clone mode, please make sure the synthesis text and prompt text are in different languages"
        )
    # if in zero_shot cross_lingual, please make sure that prompt_text and prompt_wav meets requirements
    if mode_checkbox_group in ["3s quick clone", "Cross-lingual clone"]:
        if prompt_wav is None:
            gr.Warning("Prompt audio is empty, did you forget to provide prompt audio?")
            yield (cosyvoice.sample_rate, default_data)
        if torchaudio.info(prompt_wav).sample_rate < prompt_sr:
            gr.Warning(
                "Prompt audio sample rate {} is lower than {}".format(
                    torchaudio.info(prompt_wav).sample_rate, prompt_sr
                )
            )
            yield (cosyvoice.sample_rate, default_data)
    # sft mode only use sft_dropdown
    if mode_checkbox_group in ["Pre-trained voice"]:
        if instruct_text != "" or prompt_wav is not None or prompt_text != "":
            gr.Info(
                "You are using pre-trained voice mode, prompt text/prompt audio/instruct text will be ignored!"
            )
        if sft_dropdown == "":
            gr.Warning("No pre-trained voice available!")
            yield (cosyvoice.sample_rate, default_data)
    # zero_shot mode only use prompt_wav prompt text
    if mode_checkbox_group in ["3s quick clone"]:
        if prompt_text == "":
            gr.Warning("Prompt text is empty, did you forget to enter prompt text?")
            yield (cosyvoice.sample_rate, default_data)
        if instruct_text != "":
            gr.Info(
                "You are using 3s quick clone mode, pre-trained voice/instruct text will be ignored!"
            )

    if mode_checkbox_group == "Voice blend":
        if prompt_wav_upload_b is not None:
            prompt_wav_b = prompt_wav_upload_b
        elif prompt_wav_record_b is not None:
            prompt_wav_b = prompt_wav_record_b
        else:
            prompt_wav_b = None
        if prompt_wav is None or prompt_wav_b is None:
            gr.Warning(
                "Voice blend mode requires prompt audio for both Voice A and Voice B"
            )
            yield (cosyvoice.sample_rate, default_data)
            return
        for label, wav in (("Voice A", prompt_wav), ("Voice B", prompt_wav_b)):
            if torchaudio.info(wav).sample_rate < prompt_sr:
                gr.Warning(
                    "{} prompt audio sample rate {} is lower than {}".format(
                        label, torchaudio.info(wav).sample_rate, prompt_sr
                    )
                )
                yield (cosyvoice.sample_rate, default_data)
                return
        if blend_method == "Embedding interpolation":
            logging.info("get embedding interpolation blend request")
            set_all_random_seed(seed)
            if blend_prompt_source == "a":
                blend_prompt_text = prompt_text
            elif blend_prompt_source == "b":
                blend_prompt_text = prompt_text_b
            else:
                blend_prompt_text = ""
            for i in cosyvoice.inference_zero_shot_blend(
                tts_text,
                blend_prompt_text,
                prompt_wav,
                prompt_wav_b,
                weight_a=blend_weight,
                blend_method=blend_interp_method,
                prompt_source=blend_prompt_source,
                stream=stream,
                speed=speed,
            ):
                yield (cosyvoice.sample_rate, i["tts_speech"].numpy().flatten())
        elif blend_method == "Voice conversion":
            logging.info("get voice conversion blend request")
            set_all_random_seed(seed)
            for i in cosyvoice.inference_vc_blend(
                tts_text,
                prompt_text,
                prompt_wav,
                prompt_wav_b,
                stream=stream,
                speed=speed,
            ):
                yield (cosyvoice.sample_rate, i["tts_speech"].numpy().flatten())
        else:
            logging.info("get audio concatenation blend request")
            set_all_random_seed(seed)
            try:
                for i in cosyvoice.inference_zero_shot_concat(
                    tts_text,
                    prompt_text,
                    prompt_text_b,
                    prompt_wav,
                    prompt_wav_b,
                    pause_sec=blend_pause,
                    stream=stream,
                    speed=speed,
                ):
                    yield (cosyvoice.sample_rate, i["tts_speech"].numpy().flatten())
            except ValueError as e:
                gr.Warning(str(e))
                yield (cosyvoice.sample_rate, default_data)
        return

    if mode_checkbox_group == "Pre-trained voice":
        logging.info("get sft inference request")
        set_all_random_seed(seed)
        for i in cosyvoice.inference_sft(
            tts_text, sft_dropdown, stream=stream, speed=speed
        ):
            yield (cosyvoice.sample_rate, i["tts_speech"].numpy().flatten())
    elif mode_checkbox_group == "3s quick clone":
        logging.info("get zero_shot inference request")
        set_all_random_seed(seed)
        for i in cosyvoice.inference_zero_shot(
            tts_text, prompt_text, prompt_wav, stream=stream, speed=speed
        ):
            yield (cosyvoice.sample_rate, i["tts_speech"].numpy().flatten())
    elif mode_checkbox_group == "Cross-lingual clone":
        logging.info("get cross_lingual inference request")
        set_all_random_seed(seed)
        for i in cosyvoice.inference_cross_lingual(
            tts_text, prompt_wav, stream=stream, speed=speed
        ):
            yield (cosyvoice.sample_rate, i["tts_speech"].numpy().flatten())
    else:
        logging.info("get instruct inference request")
        set_all_random_seed(seed)
        for i in cosyvoice.inference_instruct(
            tts_text, sft_dropdown, instruct_text, stream=stream, speed=speed
        ):
            yield (cosyvoice.sample_rate, i["tts_speech"].numpy().flatten())


def main():
    # Only offer modes the loaded model can actually serve: SFT voices come
    # from spk2info.pt, and natural language control is implemented only for
    # CosyVoice 1 (CosyVoice2/3 use inference_instruct2 with prompt audio).
    has_sft_spk = bool(sft_spk) and sft_spk[0] != ""
    available_modes = list(inference_mode_list)
    if not has_sft_spk:
        available_modes.remove("Pre-trained voice")
    if not has_sft_spk or cosyvoice.__class__.__name__ != "CosyVoice":
        available_modes.remove("Natural language control")
    default_mode = available_modes[0]

    with gr.Blocks(
        theme=theme,
        css="""
        .inference-section { gap: 0 !important; }
        .inference-section > .inference-config,
        .inference-section > .inference-steps { margin-top: 0 !important; margin-bottom: 0 !important; }
        """,
    ) as demo:
        gr.Markdown(
            "### Repository [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) \
                    Pre-trained models [CosyVoice-300M](https://www.modelscope.cn/models/iic/CosyVoice-300M) \
                    [CosyVoice-300M-Instruct](https://www.modelscope.cn/models/iic/CosyVoice-300M-Instruct) \
                    [CosyVoice-300M-SFT](https://www.modelscope.cn/models/iic/CosyVoice-300M-SFT)"
        )
        gr.Markdown(
            "#### Enter the text to synthesize, select an inference mode, and follow the steps"
        )

        tts_text = gr.Textbox(
            label="Enter text to synthesize",
            lines=1,
            value="I am a new generative speech model launched by the Tongyi Lab Speech Team, providing comfortable and natural speech synthesis capabilities.",
            info="Text to synthesize. For Voice blend, this is the text spoken in the blended voice.",
        )
        with gr.Column(elem_classes=["inference-section"]):
            with gr.Row(elem_classes=["inference-config"]):
                mode_checkbox_group = gr.Radio(
                    choices=available_modes,
                    label="Select inference mode",
                    value=default_mode,
                    info="Choose the inference mode. Voice blend combines two reference voices.",
                )
                sft_dropdown = gr.Dropdown(
                    choices=get_spk_choices(sft_spk),
                    label="Select pre-trained voice",
                    value=sft_spk[0],
                    scale=0.25,
                    info="Pre-trained voice used by Pre-trained voice and Natural language control modes.",
                )
                stream = gr.Radio(
                    choices=stream_mode_list,
                    label="Streaming inference",
                    value=stream_mode_list[0][1],
                    info="Stream audio chunks as they are generated. Speed control only works when streaming is off.",
                )
                speed = gr.Number(
                    value=1,
                    label="Speed (non-streaming only)",
                    minimum=0.5,
                    maximum=2.0,
                    step=0.1,
                    info="Playback speed for non-streaming inference (0.5x to 2.0x).",
                )
                with gr.Column(scale=0.25):
                    seed_button = gr.Button(value="\U0001f3b2")
                    seed = gr.Number(
                        value=0,
                        label="Random seed",
                        info="Random seed for reproducible generation. Use the dice button to randomize.",
                    )
            with gr.Column(elem_classes=["inference-steps"]):
                instruction_text = gr.Textbox(
                    label="Steps",
                    value=instruct_dict[default_mode],
                    lines=4,
                    max_lines=10,
                    interactive=False,
                )

        with gr.Row():
            prompt_wav_upload = gr.Audio(
                sources="upload",
                type="filepath",
                label="Select prompt audio file, note the sample rate should be at least 16kHz",
            )
            prompt_wav_record = gr.Audio(
                sources="microphone", type="filepath", label="Record prompt audio"
            )
        prompt_text = gr.Textbox(
            label="Enter prompt text",
            lines=1,
            placeholder="Please enter prompt text matching the prompt audio content; automatic recognition is not supported yet...",
            value="",
            info="Transcript of Voice A prompt audio. Required for 3s quick clone; used as Voice A "
            "prompt text in Voice blend. For CosyVoice 3, include the "
            "'You are a helpful assistant.<|endofprompt|>' prefix.",
        )
        with gr.Group(visible=False) as blend_method_group:
            gr.Markdown(
                "Voice A uses the prompt audio and prompt text above. Voice B uses the fields below. "
                "See the Steps panel for details on each blend method."
            )
            blend_method = gr.Radio(
                choices=blend_method_list,
                label="Voice blend method",
                value=blend_method_list[0],
                info="Embedding interpolation blends speaker embeddings; Voice conversion "
                "synthesizes with Voice A then converts to Voice B; Audio concatenation joins both prompt clips.",
            )
        with gr.Group(visible=False) as blend_voice_b_group:
            with gr.Row():
                prompt_wav_upload_b = gr.Audio(
                    sources="upload",
                    type="filepath",
                    label="Voice B: select prompt audio file, note the sample rate should be at least 16kHz",
                )
                prompt_wav_record_b = gr.Audio(
                    sources="microphone",
                    type="filepath",
                    label="Voice B: record prompt audio",
                )
            prompt_text_b = gr.Textbox(
                label="Voice B: enter prompt text",
                lines=1,
                placeholder="Please enter prompt text matching Voice B prompt audio content...",
                value="",
                info="Transcript of Voice B prompt audio. Used by embedding interpolation (Voice B prompt "
                "source) and audio concatenation. For CosyVoice 3, include the "
                "'You are a helpful assistant.<|endofprompt|>' prefix.",
            )
        with gr.Group(visible=False) as blend_embedding_group:
            with gr.Row():
                blend_weight = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.5,
                    step=0.05,
                    label="Voice A weight (embedding interpolation)",
                    info="Weight of Voice A in the blended embedding. 0.0 is Voice B only; 0.5 is an even blend; 1.0 is Voice A only.",
                )
                blend_interp_method = gr.Radio(
                    choices=blend_interp_method_list,
                    label="Embedding interpolation method",
                    value=blend_interp_method_list[0][1],
                    info="Linear is a weighted average; SLERP interpolates along the embedding sphere.",
                )
                blend_prompt_source = gr.Radio(
                    choices=blend_prompt_source_list,
                    label="Prompt tokens source (embedding interpolation)",
                    value=blend_prompt_source_list[0][1],
                    info="Which voice supplies prompt speech tokens and prompt text. Cross-lingual drops prompt tokens/text.",
                )
        with gr.Group(visible=False) as blend_concat_group:
            blend_pause = gr.Number(
                value=0.3,
                label="Pause between Voice A and Voice B clips in seconds (audio concatenation)",
                minimum=0.0,
                maximum=5.0,
                step=0.1,
                info="Silence inserted between the Voice A and Voice B prompt clips.",
            )
        instruct_text = gr.Textbox(
            label="Enter instruct text",
            lines=1,
            placeholder="Please enter instruct text.",
            value="",
            info="Instruction text for Natural language control mode.",
        )

        generate_button = gr.Button("Generate audio")

        audio_output = gr.Audio(
            label="Synthesized audio", autoplay=True, streaming=True
        )

        seed_button.click(generate_seed, inputs=[], outputs=seed)
        generate_button.click(
            generate_audio,
            inputs=[
                tts_text,
                mode_checkbox_group,
                sft_dropdown,
                prompt_text,
                prompt_wav_upload,
                prompt_wav_record,
                instruct_text,
                seed,
                stream,
                speed,
                prompt_text_b,
                prompt_wav_upload_b,
                prompt_wav_record_b,
                blend_method,
                blend_weight,
                blend_interp_method,
                blend_prompt_source,
                blend_pause,
            ],
            outputs=[audio_output],
        )
        mode_checkbox_group.change(
            fn=change_instruction,
            inputs=[mode_checkbox_group],
            outputs=[instruction_text],
        )
        mode_checkbox_group.change(
            fn=update_blend_visibility,
            inputs=[mode_checkbox_group, blend_method],
            outputs=[
                blend_method_group,
                blend_voice_b_group,
                blend_embedding_group,
                blend_concat_group,
            ],
        )
        blend_method.change(
            fn=update_blend_visibility,
            inputs=[mode_checkbox_group, blend_method],
            outputs=[
                blend_method_group,
                blend_voice_b_group,
                blend_embedding_group,
                blend_concat_group,
            ],
        )

    # Gradio 5.4.0 only populates named_endpoints in /info, but UI events call
    # endpoints by numeric fn_index and look them up in unnamed_endpoints. Mirror
    # each named endpoint into unnamed_endpoints to avoid "Too many arguments"
    # warnings when the frontend validates event payloads.
    original_get_api_info = demo.get_api_info

    def get_api_info_with_unnamed(all_endpoints=False):
        api_info = original_get_api_info(all_endpoints=all_endpoints)
        for dep in demo.config["dependencies"]:
            api_name = dep.get("api_name")
            if not api_name:
                continue
            key = api_name if api_name.startswith("/") else "/{}".format(api_name)
            if key in api_info["named_endpoints"]:
                api_info["unnamed_endpoints"][str(dep["id"])] = api_info[
                    "named_endpoints"
                ][key]
        return api_info

    demo.get_api_info = get_api_info_with_unnamed
    # Gradio's launch() self-check probes local_url with a 3s timeout. When
    # bound to 0.0.0.0 Gradio uses "localhost", which resolves to ::1 first
    # on Windows and stalls ~2s before falling back to IPv4, so the check can
    # time out. Probe the IPv4 loopback address the server actually binds.
    original_url_ok = gradio_networking.url_ok

    def url_ok_ipv4(url):
        if url.startswith(("http://localhost:", "https://localhost:")):
            url = url.replace("://localhost:", "://127.0.0.1:", 1)
        return original_url_ok(url)

    gradio_networking.url_ok = url_ok_ipv4
    demo.queue(max_size=4, default_concurrency_limit=2)
    demo.launch(server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--model_dir",
        type=str,
        default="pretrained_models/CosyVoice2-0.5B",
        help="local path or modelscope repo id",
    )
    args = parser.parse_args()
    print(f"Loading model from {args.model_dir}...", flush=True)
    cosyvoice = AutoModel(model_dir=args.model_dir)
    print("Model loaded, starting web UI...", flush=True)

    sft_spk = cosyvoice.list_available_spks()
    if len(sft_spk) == 0:
        sft_spk = [""]
    prompt_sr = 16000
    default_data = np.zeros(cosyvoice.sample_rate)
    main()
