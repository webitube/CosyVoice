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
]
instruct_dict = {
    "Pre-trained voice": "1. Select a pre-trained voice\n2. Click the generate audio button",
    "3s quick clone": "1. Select a prompt audio file or record prompt audio, note it should not exceed 30s; "
    "if both are provided, the prompt audio file takes priority\n2. Enter the prompt text\n3. Click the generate audio button",
    "Cross-lingual clone": "1. Select a prompt audio file or record prompt audio, note it should not exceed 30s; "
    "if both are provided, the prompt audio file takes priority\n2. Click the generate audio button",
    "Natural language control": "1. Select a pre-trained voice\n2. Enter the instruct text\n3. Click the generate audio button",
}
stream_mode_list = [("No", False), ("Yes", True)]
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


def get_spk_choices(spks):
    return [(spk_label_map.get(spk, spk), spk) for spk in spks]


def generate_seed():
    seed = random.randint(1, 100000000)
    return {"__type__": "update", "value": seed}


def change_instruction(mode_checkbox_group):
    return instruct_dict[mode_checkbox_group]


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
    with gr.Blocks() as demo:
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
        )
        with gr.Row():
            mode_checkbox_group = gr.Radio(
                choices=inference_mode_list,
                label="Select inference mode",
                value=inference_mode_list[0],
            )
            instruction_text = gr.Text(
                label="Steps", value=instruct_dict[inference_mode_list[0]], scale=0.5
            )
            sft_dropdown = gr.Dropdown(
                choices=get_spk_choices(sft_spk),
                label="Select pre-trained voice",
                value=sft_spk[0],
                scale=0.25,
            )
            stream = gr.Radio(
                choices=stream_mode_list,
                label="Streaming inference",
                value=stream_mode_list[0][1],
            )
            speed = gr.Number(
                value=1,
                label="Speed (non-streaming only)",
                minimum=0.5,
                maximum=2.0,
                step=0.1,
            )
            with gr.Column(scale=0.25):
                seed_button = gr.Button(value="\U0001f3b2")
                seed = gr.Number(value=0, label="Random seed")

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
        )
        instruct_text = gr.Textbox(
            label="Enter instruct text",
            lines=1,
            placeholder="Please enter instruct text.",
            value="",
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
            ],
            outputs=[audio_output],
        )
        mode_checkbox_group.change(
            fn=change_instruction,
            inputs=[mode_checkbox_group],
            outputs=[instruction_text],
        )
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
    cosyvoice = AutoModel(model_dir=args.model_dir)

    sft_spk = cosyvoice.list_available_spks()
    if len(sft_spk) == 0:
        sft_spk = [""]
    prompt_sr = 16000
    default_data = np.zeros(cosyvoice.sample_rate)
    main()
