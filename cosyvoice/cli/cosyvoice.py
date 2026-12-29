# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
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
import os
import time
from typing import Generator
from tqdm import tqdm
from hyperpyyaml import load_hyperpyyaml
from modelscope import snapshot_download
import torch
from cosyvoice.cli.frontend import CosyVoiceFrontEnd
from cosyvoice.cli.model import CosyVoiceModel, CosyVoice2Model, CosyVoice3Model
from cosyvoice.cli.voice_blend import blend_embeddings, combine_prompt_texts, concatenate_audio_files, save_waveform_to_temp_wav
from cosyvoice.utils.file_utils import logging
from cosyvoice.utils.class_utils import get_model_type
from cosyvoice.utils.common import COSYVOICE3_PROMPT_PREFIX, ensure_cosyvoice3_prefix


class CosyVoice:

    def __init__(self, model_dir, load_jit=False, load_trt=False, fp16=False, trt_concurrent=1):
        self.model_dir = model_dir
        self.fp16 = fp16
        if not os.path.exists(model_dir):
            model_dir = snapshot_download(model_dir)
        hyper_yaml_path = '{}/cosyvoice.yaml'.format(model_dir)
        if not os.path.exists(hyper_yaml_path):
            raise ValueError('{} not found!'.format(hyper_yaml_path))
        with open(hyper_yaml_path, 'r') as f:
            configs = load_hyperpyyaml(f)
        assert get_model_type(configs) == CosyVoiceModel, 'do not use {} for CosyVoice initialization!'.format(model_dir)
        self.frontend = CosyVoiceFrontEnd(configs['get_tokenizer'],
                                          configs['feat_extractor'],
                                          '{}/campplus.onnx'.format(model_dir),
                                          '{}/speech_tokenizer_v1.onnx'.format(model_dir),
                                          '{}/spk2info.pt'.format(model_dir),
                                          configs['allowed_special'])
        self.sample_rate = configs['sample_rate']
        if torch.cuda.is_available() is False and (load_jit is True or load_trt is True or fp16 is True):
            load_jit, load_trt, fp16 = False, False, False
            logging.warning('no cuda device, set load_jit/load_trt/fp16 to False')
        self.model = CosyVoiceModel(configs['llm'], configs['flow'], configs['hift'], fp16)
        self.model.load('{}/llm.pt'.format(model_dir),
                        '{}/flow.pt'.format(model_dir),
                        '{}/hift.pt'.format(model_dir))
        if load_jit:
            self.model.load_jit('{}/llm.text_encoder.{}.zip'.format(model_dir, 'fp16' if self.fp16 is True else 'fp32'),
                                '{}/llm.llm.{}.zip'.format(model_dir, 'fp16' if self.fp16 is True else 'fp32'),
                                '{}/flow.encoder.{}.zip'.format(model_dir, 'fp16' if self.fp16 is True else 'fp32'))
        if load_trt:
            self.model.load_trt('{}/flow.decoder.estimator.{}.mygpu.plan'.format(model_dir, 'fp16' if self.fp16 is True else 'fp32'),
                                '{}/flow.decoder.estimator.fp32.onnx'.format(model_dir),
                                trt_concurrent,
                                self.fp16)
        del configs

    def list_available_spks(self):
        spks = list(self.frontend.spk2info.keys())
        return spks

    def add_zero_shot_spk(self, prompt_text, prompt_wav, zero_shot_spk_id):
        assert zero_shot_spk_id != '', 'do not use empty zero_shot_spk_id'
        model_input = self.frontend.frontend_zero_shot('', prompt_text, prompt_wav, self.sample_rate, '')
        del model_input['text']
        del model_input['text_len']
        self.frontend.spk2info[zero_shot_spk_id] = model_input
        return True

    def save_spkinfo(self):
        torch.save(self.frontend.spk2info, '{}/spk2info.pt'.format(self.model_dir))

    def _ensure_cosyvoice3_prefix(self, tts_text):
        if not isinstance(self, CosyVoice3):
            return tts_text
        if isinstance(tts_text, Generator):
            def prefixed_generator():
                first = True
                for chunk in tts_text:
                    if first:
                        chunk = ensure_cosyvoice3_prefix(chunk)
                        first = False
                    yield chunk
            return prefixed_generator()
        return ensure_cosyvoice3_prefix(tts_text)

    def extract_spk_embedding(self, prompt_wav):
        return self.frontend._extract_spk_embedding(prompt_wav)

    def blend_spk_embeddings(self, prompt_wav_a, prompt_wav_b, weight_a=0.5, method='linear'):
        emb_a = self.frontend._extract_spk_embedding(prompt_wav_a)
        emb_b = self.frontend._extract_spk_embedding(prompt_wav_b)
        return blend_embeddings(emb_a, emb_b, weight_a=weight_a, method=method)

    def add_blended_spk(self, prompt_text, prompt_wav_a, prompt_wav_b, zero_shot_spk_id,
                        weight_a=0.5, blend_method='linear', prompt_source='a'):
        """Store a blended voice as a reusable zero-shot speaker preset.

        Call ``save_spkinfo()`` afterwards to persist the preset to ``spk2info.pt``.
        """
        assert zero_shot_spk_id != '', 'do not use empty zero_shot_spk_id'
        if prompt_source not in ('a', 'b', 'cross_lingual'):
            raise ValueError("prompt_source must be 'a', 'b' or 'cross_lingual', got '{}'".format(prompt_source))
        prompt_text = prompt_text or ''
        prompt_wav = prompt_wav_b if prompt_source == 'b' else prompt_wav_a
        model_input = self.frontend.frontend_zero_shot('', prompt_text, prompt_wav, self.sample_rate, '')
        del model_input['text']
        del model_input['text_len']
        blended_embedding = self.blend_spk_embeddings(prompt_wav_a, prompt_wav_b, weight_a=weight_a, method=blend_method)
        model_input['llm_embedding'] = blended_embedding
        model_input['flow_embedding'] = blended_embedding
        self.frontend.spk2info[zero_shot_spk_id] = model_input
        return True

    def inference_zero_shot_blend(self, tts_text, prompt_text, prompt_wav_a, prompt_wav_b,
                                  weight_a=0.5, blend_method='linear', prompt_source='a',
                                  stream=False, speed=1.0, text_frontend=True):
        """Synthesize with a speaker embedding interpolated from two reference voices.

        ``prompt_source`` selects which voice supplies the prompt speech tokens and
        acoustic prompt: ``'a'``, ``'b'``, or ``'cross_lingual'`` (drops the prompt
        text and prompt speech tokens from the LLM). When ``prompt_text`` is empty,
        cross-lingual conditioning is used regardless of ``prompt_source``.
        """
        if prompt_source not in ('a', 'b', 'cross_lingual'):
            raise ValueError("prompt_source must be 'a', 'b' or 'cross_lingual', got '{}'".format(prompt_source))
        prompt_text = prompt_text or ''
        blended_embedding = self.blend_spk_embeddings(prompt_wav_a, prompt_wav_b, weight_a=weight_a, method=blend_method)
        use_cross_lingual = prompt_source == 'cross_lingual' or prompt_text.strip() == ''
        if use_cross_lingual:
            tts_text = self._ensure_cosyvoice3_prefix(tts_text)
        prompt_wav = prompt_wav_b if prompt_source == 'b' else prompt_wav_a
        prompt_text = self.frontend.text_normalize(prompt_text, split=False, text_frontend=text_frontend)
        for i in tqdm(self.frontend.text_normalize(tts_text, split=True, text_frontend=text_frontend)):
            if use_cross_lingual:
                model_input = self.frontend.frontend_cross_lingual(i, prompt_wav, self.sample_rate, '')
            else:
                model_input = self.frontend.frontend_zero_shot(i, prompt_text, prompt_wav, self.sample_rate, '')
            model_input['llm_embedding'] = blended_embedding
            model_input['flow_embedding'] = blended_embedding
            start_time = time.time()
            logging.info('synthesis text {}'.format(i))
            for model_output in self.model.tts(**model_input, stream=stream, speed=speed):
                speech_len = model_output['tts_speech'].shape[1] / self.sample_rate
                logging.info('yield speech len {}, rtf {}'.format(speech_len, (time.time() - start_time) / speech_len))
                yield model_output
                start_time = time.time()

    def inference_vc_blend(self, tts_text, prompt_text, prompt_wav_a, prompt_wav_b,
                           stream=False, speed=1.0, text_frontend=True):
        """Two-step voice blend: synthesize with voice A, then convert to voice B."""
        prompt_text = prompt_text or ''
        speech_chunks = []
        if prompt_text.strip() == '':
            for model_output in self.inference_cross_lingual(tts_text, prompt_wav_a, stream=False, speed=1.0, text_frontend=text_frontend):
                speech_chunks.append(model_output['tts_speech'])
        else:
            for model_output in self.inference_zero_shot(tts_text, prompt_text, prompt_wav_a, stream=False, speed=1.0, text_frontend=text_frontend):
                speech_chunks.append(model_output['tts_speech'])
        if len(speech_chunks) == 0:
            return
        source_speech = torch.cat(speech_chunks, dim=1)
        source_wav = save_waveform_to_temp_wav(source_speech, self.sample_rate)
        try:
            for model_output in self.inference_vc(source_wav, prompt_wav_b, stream=stream, speed=speed):
                yield model_output
        finally:
            if os.path.exists(source_wav):
                os.remove(source_wav)

    def inference_zero_shot_concat(self, tts_text, prompt_text_a, prompt_text_b, prompt_wav_a, prompt_wav_b,
                                   pause_sec=0.3, stream=False, speed=1.0, text_frontend=True):
        """Blend two voices by concatenating their prompt audio into one reference clip."""
        combined_wav = concatenate_audio_files(prompt_wav_a, prompt_wav_b, pause_sec=pause_sec)
        prompt_text = combine_prompt_texts(prompt_text_a, prompt_text_b)
        try:
            if prompt_text == '':
                for model_output in self.inference_cross_lingual(tts_text, combined_wav, stream=stream, speed=speed, text_frontend=text_frontend):
                    yield model_output
            else:
                for model_output in self.inference_zero_shot(tts_text, prompt_text, combined_wav, stream=stream, speed=speed, text_frontend=text_frontend):
                    yield model_output
        finally:
            if os.path.exists(combined_wav):
                os.remove(combined_wav)

    def inference_sft(self, tts_text, spk_id, stream=False, speed=1.0, text_frontend=True):
        for i in tqdm(self.frontend.text_normalize(tts_text, split=True, text_frontend=text_frontend)):
            model_input = self.frontend.frontend_sft(i, spk_id)
            if isinstance(self, CosyVoice3):
                # CosyVoice3 LLM requires the <|endofprompt|> marker in prompt_text
                prompt_text, prompt_text_len = self.frontend._extract_text_token(COSYVOICE3_PROMPT_PREFIX)
                model_input['prompt_text'] = prompt_text
                model_input['prompt_text_len'] = prompt_text_len
            start_time = time.time()
            logging.info('synthesis text {}'.format(i))
            for model_output in self.model.tts(**model_input, stream=stream, speed=speed):
                speech_len = model_output['tts_speech'].shape[1] / self.sample_rate
                logging.info('yield speech len {}, rtf {}'.format(speech_len, (time.time() - start_time) / speech_len))
                yield model_output
                start_time = time.time()

    def inference_zero_shot(self, tts_text, prompt_text, prompt_wav, zero_shot_spk_id='', stream=False, speed=1.0, text_frontend=True):
        prompt_text = prompt_text or ''
        if prompt_text.strip() == '':
            has_prompt_text = False
            if zero_shot_spk_id != '':
                stored_prompt_text = self.frontend.spk2info.get(zero_shot_spk_id, {}).get('prompt_text')
                has_prompt_text = stored_prompt_text is not None and stored_prompt_text.shape[1] > 0
            if not has_prompt_text:
                tts_text = self._ensure_cosyvoice3_prefix(tts_text)
        prompt_text = self.frontend.text_normalize(prompt_text, split=False, text_frontend=text_frontend)
        for i in tqdm(self.frontend.text_normalize(tts_text, split=True, text_frontend=text_frontend)):
            if (not isinstance(i, Generator)) and len(i) < 0.5 * len(prompt_text):
                logging.warning('synthesis text {} too short than prompt text {}, this may lead to bad performance'.format(i, prompt_text))
            model_input = self.frontend.frontend_zero_shot(i, prompt_text, prompt_wav, self.sample_rate, zero_shot_spk_id)
            start_time = time.time()
            logging.info('synthesis text {}'.format(i))
            for model_output in self.model.tts(**model_input, stream=stream, speed=speed):
                speech_len = model_output['tts_speech'].shape[1] / self.sample_rate
                logging.info('yield speech len {}, rtf {}'.format(speech_len, (time.time() - start_time) / speech_len))
                yield model_output
                start_time = time.time()

    def inference_cross_lingual(self, tts_text, prompt_wav, zero_shot_spk_id='', stream=False, speed=1.0, text_frontend=True):
        tts_text = self._ensure_cosyvoice3_prefix(tts_text)
        for i in tqdm(self.frontend.text_normalize(tts_text, split=True, text_frontend=text_frontend)):
            model_input = self.frontend.frontend_cross_lingual(i, prompt_wav, self.sample_rate, zero_shot_spk_id)
            start_time = time.time()
            logging.info('synthesis text {}'.format(i))
            for model_output in self.model.tts(**model_input, stream=stream, speed=speed):
                speech_len = model_output['tts_speech'].shape[1] / self.sample_rate
                logging.info('yield speech len {}, rtf {}'.format(speech_len, (time.time() - start_time) / speech_len))
                yield model_output
                start_time = time.time()

    def inference_instruct(self, tts_text, spk_id, instruct_text, stream=False, speed=1.0, text_frontend=True):
        assert self.__class__.__name__ == 'CosyVoice', 'inference_instruct is only implemented for CosyVoice!'
        instruct_text = self.frontend.text_normalize(instruct_text, split=False, text_frontend=text_frontend)
        for i in tqdm(self.frontend.text_normalize(tts_text, split=True, text_frontend=text_frontend)):
            model_input = self.frontend.frontend_instruct(i, spk_id, instruct_text)
            start_time = time.time()
            logging.info('synthesis text {}'.format(i))
            for model_output in self.model.tts(**model_input, stream=stream, speed=speed):
                speech_len = model_output['tts_speech'].shape[1] / self.sample_rate
                logging.info('yield speech len {}, rtf {}'.format(speech_len, (time.time() - start_time) / speech_len))
                yield model_output
                start_time = time.time()

    def inference_vc(self, source_wav, prompt_wav, stream=False, speed=1.0):
        model_input = self.frontend.frontend_vc(source_wav, prompt_wav, self.sample_rate)
        start_time = time.time()
        for model_output in self.model.tts(**model_input, stream=stream, speed=speed):
            speech_len = model_output['tts_speech'].shape[1] / self.sample_rate
            logging.info('yield speech len {}, rtf {}'.format(speech_len, (time.time() - start_time) / speech_len))
            yield model_output
            start_time = time.time()


class CosyVoice2(CosyVoice):

    def __init__(self, model_dir, load_jit=False, load_trt=False, load_vllm=False, fp16=False, trt_concurrent=1):
        self.model_dir = model_dir
        self.fp16 = fp16
        if not os.path.exists(model_dir):
            model_dir = snapshot_download(model_dir)
        hyper_yaml_path = '{}/cosyvoice2.yaml'.format(model_dir)
        if not os.path.exists(hyper_yaml_path):
            raise ValueError('{} not found!'.format(hyper_yaml_path))
        with open(hyper_yaml_path, 'r') as f:
            configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': os.path.join(model_dir, 'CosyVoice-BlankEN')})
        assert get_model_type(configs) == CosyVoice2Model, 'do not use {} for CosyVoice2 initialization!'.format(model_dir)
        self.frontend = CosyVoiceFrontEnd(configs['get_tokenizer'],
                                          configs['feat_extractor'],
                                          '{}/campplus.onnx'.format(model_dir),
                                          '{}/speech_tokenizer_v2.onnx'.format(model_dir),
                                          '{}/spk2info.pt'.format(model_dir),
                                          configs['allowed_special'])
        self.sample_rate = configs['sample_rate']
        if torch.cuda.is_available() is False and (load_jit is True or load_trt is True or load_vllm is True or fp16 is True):
            load_jit, load_trt, load_vllm, fp16 = False, False, False, False
            logging.warning('no cuda device, set load_jit/load_trt/load_vllm/fp16 to False')
        self.model = CosyVoice2Model(configs['llm'], configs['flow'], configs['hift'], fp16)
        self.model.load('{}/llm.pt'.format(model_dir),
                        '{}/flow.pt'.format(model_dir),
                        '{}/hift.pt'.format(model_dir))
        if load_vllm:
            self.model.load_vllm('{}/vllm'.format(model_dir))
        if load_jit:
            self.model.load_jit('{}/flow.encoder.{}.zip'.format(model_dir, 'fp16' if self.fp16 is True else 'fp32'))
        if load_trt:
            self.model.load_trt('{}/flow.decoder.estimator.{}.mygpu.plan'.format(model_dir, 'fp16' if self.fp16 is True else 'fp32'),
                                '{}/flow.decoder.estimator.fp32.onnx'.format(model_dir),
                                trt_concurrent,
                                self.fp16)
        del configs

    def inference_instruct2(self, tts_text, instruct_text, prompt_wav, zero_shot_spk_id='', stream=False, speed=1.0, text_frontend=True):
        for i in tqdm(self.frontend.text_normalize(tts_text, split=True, text_frontend=text_frontend)):
            model_input = self.frontend.frontend_instruct2(i, instruct_text, prompt_wav, self.sample_rate, zero_shot_spk_id)
            start_time = time.time()
            logging.info('synthesis text {}'.format(i))
            for model_output in self.model.tts(**model_input, stream=stream, speed=speed):
                speech_len = model_output['tts_speech'].shape[1] / self.sample_rate
                logging.info('yield speech len {}, rtf {}'.format(speech_len, (time.time() - start_time) / speech_len))
                yield model_output
                start_time = time.time()


class CosyVoice3(CosyVoice2):

    def __init__(self, model_dir, load_trt=False, load_vllm=False, fp16=False, trt_concurrent=1):
        self.model_dir = model_dir
        self.fp16 = fp16
        if not os.path.exists(model_dir):
            model_dir = snapshot_download(model_dir)
        hyper_yaml_path = '{}/cosyvoice3.yaml'.format(model_dir)
        if not os.path.exists(hyper_yaml_path):
            raise ValueError('{} not found!'.format(hyper_yaml_path))
        with open(hyper_yaml_path, 'r') as f:
            configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': os.path.join(model_dir, 'CosyVoice-BlankEN')})
        assert get_model_type(configs) == CosyVoice3Model, 'do not use {} for CosyVoice3 initialization!'.format(model_dir)
        self.frontend = CosyVoiceFrontEnd(configs['get_tokenizer'],
                                          configs['feat_extractor'],
                                          '{}/campplus.onnx'.format(model_dir),
                                          '{}/speech_tokenizer_v3.onnx'.format(model_dir),
                                          '{}/spk2info.pt'.format(model_dir),
                                          configs['allowed_special'])
        self.sample_rate = configs['sample_rate']
        if torch.cuda.is_available() is False and (load_trt is True or fp16 is True):
            load_trt, fp16 = False, False
            logging.warning('no cuda device, set load_trt/fp16 to False')
        self.model = CosyVoice3Model(configs['llm'], configs['flow'], configs['hift'], fp16)
        self.model.load('{}/llm.pt'.format(model_dir),
                        '{}/flow.pt'.format(model_dir),
                        '{}/hift.pt'.format(model_dir))
        if load_vllm:
            self.model.load_vllm('{}/vllm'.format(model_dir))
        if load_trt:
            if self.fp16 is True:
                logging.warning('DiT tensorRT fp16 engine have some performance issue, use at caution!')
            self.model.load_trt('{}/flow.decoder.estimator.{}.mygpu.plan'.format(model_dir, 'fp16' if self.fp16 is True else 'fp32'),
                                '{}/flow.decoder.estimator.fp32.onnx'.format(model_dir),
                                trt_concurrent,
                                self.fp16)
        del configs


def AutoModel(**kwargs):
    if not os.path.exists(kwargs['model_dir']):
        kwargs['model_dir'] = snapshot_download(kwargs['model_dir'])
    if os.path.exists('{}/cosyvoice.yaml'.format(kwargs['model_dir'])):
        return CosyVoice(**kwargs)
    elif os.path.exists('{}/cosyvoice2.yaml'.format(kwargs['model_dir'])):
        return CosyVoice2(**kwargs)
    elif os.path.exists('{}/cosyvoice3.yaml'.format(kwargs['model_dir'])):
        return CosyVoice3(**kwargs)
    else:
        raise TypeError('No valid model type found!')
