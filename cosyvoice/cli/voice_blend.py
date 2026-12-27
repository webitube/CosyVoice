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
"""Helpers for blending two voices into a new speaker."""

import os
import tempfile

import torch
import torch.nn.functional as F
import torchaudio


def normalize_embedding(embedding):
    """L2-normalize a speaker embedding along its last dimension."""
    return F.normalize(embedding.to(torch.float32), p=2, dim=-1)


def _slerp(emb_a, emb_b, weight_a):
    emb_a = normalize_embedding(emb_a)
    emb_b = normalize_embedding(emb_b)
    dot = (emb_a * emb_b).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    near_parallel = sin_omega.abs() < 1e-6
    safe_sin = torch.where(near_parallel, torch.ones_like(sin_omega), sin_omega)
    w_a = torch.where(
        near_parallel,
        torch.full_like(omega, 1.0 - weight_a),
        torch.sin((1.0 - weight_a) * omega) / safe_sin,
    )
    w_b = torch.where(
        near_parallel,
        torch.full_like(omega, weight_a),
        torch.sin(weight_a * omega) / safe_sin,
    )
    return w_a * emb_a + w_b * emb_b


def blend_embeddings(emb_a, emb_b, weight_a=0.5, method="linear"):
    """Blend two speaker embeddings into a unit-length embedding.

    Args:
        emb_a: Speaker embedding for voice A, shape (..., dim).
        emb_b: Speaker embedding for voice B, shape (..., dim).
        weight_a: Weight of voice A in [0, 1]. Voice B receives ``1 - weight_a``.
        method: ``'linear'`` for a weighted average or ``'slerp'`` for spherical
            interpolation.
    """
    if not 0.0 <= weight_a <= 1.0:
        raise ValueError("weight_a must be between 0 and 1, got {}".format(weight_a))
    if emb_a.shape != emb_b.shape:
        raise ValueError(
            "embedding shapes do not match: {} vs {}".format(emb_a.shape, emb_b.shape)
        )
    if method == "linear":
        blended = weight_a * emb_a.to(torch.float32) + (1.0 - weight_a) * emb_b.to(
            torch.float32
        )
    elif method == "slerp":
        blended = _slerp(emb_a, emb_b, weight_a)
    else:
        raise ValueError(
            "unknown blend method '{}', expected 'linear' or 'slerp'".format(method)
        )
    norm = blended.norm(dim=-1, keepdim=True)
    # Antiparallel embeddings can cancel out; fall back to voice A in that case.
    return torch.where(
        norm < 1e-8, emb_a.to(torch.float32), blended / norm.clamp_min(1e-8)
    )


def combine_prompt_texts(prompt_text_a, prompt_text_b):
    """Join two prompt transcripts, keeping a single CosyVoice 3 prefix if present."""
    prompt_text_a = (prompt_text_a or "").strip()
    prompt_text_b = (prompt_text_b or "").strip()
    if not prompt_text_a:
        return prompt_text_b
    if not prompt_text_b:
        return prompt_text_a
    marker = "<|endofprompt|>"
    if marker in prompt_text_a or marker in prompt_text_b:
        prefix = ""
        bodies = []
        for text in (prompt_text_a, prompt_text_b):
            if marker in text:
                text_prefix, body = text.split(marker, 1)
                if not prefix:
                    prefix = text_prefix
                bodies.append(body.strip())
            else:
                bodies.append(text)
        body = " ".join(part for part in bodies if part)
        return "{}{}{}".format(prefix, marker, body)
    return "{} {}".format(prompt_text_a, prompt_text_b)


def concatenate_audio_files(
    path_a, path_b, pause_sec=0.3, target_sr=24000, max_duration=30.0
):
    """Concatenate two audio files with a pause between them.

    Returns the path to a temporary mono wav file. The caller is responsible for
    deleting the file.
    """
    pause_sec = 0.3 if pause_sec is None else pause_sec
    if pause_sec < 0:
        raise ValueError("pause_sec must be non-negative, got {}".format(pause_sec))
    wav_a, sr_a = torchaudio.load(path_a)
    wav_b, sr_b = torchaudio.load(path_b)
    wav_a = wav_a.mean(dim=0, keepdim=True)
    wav_b = wav_b.mean(dim=0, keepdim=True)
    if sr_a != target_sr:
        wav_a = torchaudio.functional.resample(wav_a, sr_a, target_sr)
    if sr_b != target_sr:
        wav_b = torchaudio.functional.resample(wav_b, sr_b, target_sr)
    pause = torch.zeros(1, int(round(pause_sec * target_sr)), dtype=wav_a.dtype)
    combined = torch.cat([wav_a, pause, wav_b], dim=1)
    duration = combined.shape[1] / target_sr
    if max_duration is not None and duration > max_duration:
        raise ValueError(
            "concatenated prompt audio is {:.1f}s, which exceeds the {:.0f}s limit".format(
                duration, max_duration
            )
        )
    fd, out_path = tempfile.mkstemp(suffix=".wav", prefix="cosyvoice_concat_")
    os.close(fd)
    try:
        torchaudio.save(out_path, combined, target_sr)
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise
    return out_path


def save_waveform_to_temp_wav(waveform, sample_rate, prefix="cosyvoice_blend_"):
    """Save a waveform tensor to a temporary wav file and return its path."""
    fd, out_path = tempfile.mkstemp(suffix=".wav", prefix=prefix)
    os.close(fd)
    try:
        torchaudio.save(out_path, waveform.cpu(), sample_rate)
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise
    return out_path
