import os, time, argparse, warnings, json, io
warnings.simplefilter("ignore")
from pathlib import Path

import yaml, requests
import numpy as np
import soundfile as sf
import torch, torchaudio
from demucs.pretrained import get_model
from demucs.apply import apply_model

# ComfyUI helper
import folder_paths

models_dir = Path(folder_paths.models_dir) / "YingMusic-SVC"

# ======= your project imports (keep same as original) =======
from .modules.commons import build_model, recursive_munch, load_checkpoint
from .modules.rmvpe import RMVPE
from .modules.campplus.DTDNN import CAMPPlus
from .modules.audio import mel_spectrogram
from .mm4 import preprocess_voice_conversion
from .hf_utils import load_custom_model_from_hf
from .Remix.auger import echo_then_reverb_save  # optional post-process


# ---------------------------------------------------------------------
# Small utils
# ---------------------------------------------------------------------
def _str2bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in ("yes", "true", "t", "y", "1"):
        return True
    if v in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _crossfade(chunk1, chunk2, overlap):
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


def _audio_dict_to_mono_wave(audio):
    """
    ComfyUI AUDIO dict -> torch.Tensor shape [1, T] float32
    """
    wf = audio["waveform"]
    sr = int(audio["sample_rate"])

    # wf can be [B,C,T] or [C,T] or [T]
    if wf.dim() == 3:
        wf = wf[0]  # [C,T]
    if wf.dim() == 2:
        wf = wf.mean(dim=0, keepdim=True)  # mono [1,T]
    elif wf.dim() == 1:
        wf = wf.unsqueeze(0)  # [1,T]
    wf = wf.float().contiguous()
    return wf, sr


def _mono_wave_to_audio_dict(wave_1t, sr):
    """
    torch.Tensor [1, T] -> ComfyUI AUDIO dict with [1,1,T]
    """
    if wave_1t.dim() == 1:
        wave_1t = wave_1t.unsqueeze(0)
    wave_bct = wave_1t.unsqueeze(0)  # [1,1,T]
    return {"waveform": wave_bct, "sample_rate": int(sr)}


def _mix_waves(vocal_1t: torch.Tensor, acc_1t: torch.Tensor, vocal_gain=1.0, acc_gain=1.0):
    """
    vocal_1t, acc_1t: [1, T] float
    returns mixed [1, T]
    """
    T = max(vocal_1t.size(-1), acc_1t.size(-1))

    def pad_to(x, T):
        if x.size(-1) == T:
            return x
        pad = T - x.size(-1)
        return torch.nn.functional.pad(x, (0, pad))

    v = pad_to(vocal_1t, T) * float(vocal_gain)
    a = pad_to(acc_1t, T) * float(acc_gain)

    y = v + a

    # 防止爆音：简单 peak normalize（只在超过 1 时缩放）
    peak = y.abs().max().clamp(min=1e-6)
    if peak > 1.0:
        y = y / peak

    return y

# ---------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------
_MODEL_CACHE = {}  # key -> bundle


def load_models_api(checkpoint_path, config_path, device, fp16: bool):
    """
    Returns model_bundle:
      (model, semantic_fn, f0_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args, config)
    """
    #print(f"[YingMusicSVC] load checkpoint: {checkpoint_path}")
    #print(f"[YingMusicSVC] load config: {config_path}")

    config = yaml.safe_load(open(config_path, "r"))
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = "DiT"

    model = build_model(model_params, stage="DiT")
    sr_cfg = int(config["preprocess_params"]["sr"])

    # checkpoint
    model, _, _, _ = load_checkpoint(
        model,
        None,
        checkpoint_path,
        load_only_params=True,
        ignore_modules=[],
        is_distributed=False,
    )

    for key in model:
        model[key].eval()
        model[key].to(device)

    # cache setup
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    # f0 extractor
    #rmvpe_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
    rmvpe_path = str(models_dir / "lj1995/VoiceConversionWebUI/rmvpe.pt")
    f0_extractor = RMVPE(rmvpe_path, is_half=False, device=device)
    f0_fn = f0_extractor.infer_from_audio

    # campplus
    #campplus_ckpt_path = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None)
    campplus_ckpt_path = str(models_dir / "funasr/campplus/campplus_cn_common.bin")
    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
    campplus_model.eval().to(device)

    # vocoder
    vocoder_type = model_params.vocoder.type
    if vocoder_type != "bigvgan":
        raise ValueError(f"Unknown vocoder type: {vocoder_type}")

    from .modules.bigvgan import bigvgan
    #bigvgan_name = model_params.vocoder.name
    bigvgan_name = str(models_dir / model_params.vocoder.name)
    bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)
    bigvgan_model.remove_weight_norm()
    bigvgan_model = bigvgan_model.eval().to(device)
    vocoder_fn = bigvgan_model

    # speech tokenizer (whisper encoder)
    speech_tokenizer_type = model_params.speech_tokenizer.type
    if speech_tokenizer_type != "whisper":
        raise ValueError(f"Unknown speech tokenizer type: {speech_tokenizer_type}")

    from transformers import AutoFeatureExtractor, WhisperModel

    #whisper_name = model_params.speech_tokenizer.name
    whisper_name = str(models_dir / model_params.speech_tokenizer.name)
    whisper_dtype = torch.float16 if (fp16 and device.type == "cuda") else torch.float32
    whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=whisper_dtype).to(device)
    del whisper_model.decoder
    whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_name)

    @torch.no_grad()
    def semantic_fn(waves_16k):
        # waves_16k: [1, T]
        ori_inputs = whisper_feature_extractor(
            [waves_16k.squeeze(0).cpu().numpy()],
            return_tensors="pt",
            return_attention_mask=True,
        )
        ori_input_features = whisper_model._mask_input_features(
            ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
        ).to(device)

        ori_outputs = whisper_model.encoder(
            ori_input_features.to(whisper_model.encoder.dtype),
            head_mask=None,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        S_ori = ori_outputs.last_hidden_state.to(torch.float32)
        S_ori = S_ori[:, : waves_16k.size(-1) // 320 + 1]
        return S_ori

    # mel
    mel_fn_args = {
        "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
        "win_size": config["preprocess_params"]["spect_params"]["win_length"],
        "hop_size": config["preprocess_params"]["spect_params"]["hop_length"],
        "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
        "sampling_rate": sr_cfg,
        "fmin": config["preprocess_params"]["spect_params"].get("fmin", 0),
        "fmax": None if config["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
        "center": False,
    }

    def to_mel(x):
        return mel_spectrogram(x, **mel_fn_args)

    return (model, semantic_fn, f0_fn, vocoder_fn, campplus_model, to_mel, mel_fn_args, config)


# ---------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------
@torch.no_grad()
def run_vc(
    input_vocals_dict,
    ref_vocals_dict,
    model_bundle,
    device,
    diffusion_steps=30,
    length_adjust=1.0,
    inference_cfg_rate=0.7,
    f0_condition=True,
    semi_tone_shift=None,
    fp16=False,
):
    model, semantic_fn, f0_fn, vocoder_fn, campplus_model, mel_fn, mel_fn_args, config = model_bundle

    use_style_residual = config["model_params"]["length_regulator"].get("use_style_residual", False)
    forch_pitch_shift = semi_tone_shift

    # NOTE: your original code overrides sr/hop when f0_condition:
    sr = 22050 if not f0_condition else 44100
    hop_length = 256 if not f0_condition else 512

    max_context_window = sr // hop_length * 30
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_length

    # source/target -> mono waves
    src_wf, src_sr = _audio_dict_to_mono_wave(input_vocals_dict)
    tgt_wf, tgt_sr = _audio_dict_to_mono_wave(ref_vocals_dict)

    # resample to sr used by pipeline
    if src_sr != sr:
        src_wf = torchaudio.functional.resample(src_wf, src_sr, sr)
    if tgt_sr != sr:
        tgt_wf = torchaudio.functional.resample(tgt_wf, tgt_sr, sr)

    src_wf = src_wf.to(device)
    ref_wf = tgt_wf[:, : sr * 25].to(device)  # keep 25s like original

    time_vc_start = time.time()

    # semantic from 16k
    converted_waves_16k = torchaudio.functional.resample(src_wf, sr, 16000)

    if converted_waves_16k.size(-1) <= 16000 * 30:
        S_alt = semantic_fn(converted_waves_16k)
    else:
        overlapping_time = 5
        S_alt_list = []
        buffer = None
        traversed_time = 0
        while traversed_time < converted_waves_16k.size(-1):
            if buffer is None:
                chunk = converted_waves_16k[:, traversed_time : traversed_time + 16000 * 30]
            else:
                chunk = torch.cat(
                    [buffer, converted_waves_16k[:, traversed_time : traversed_time + 16000 * (30 - overlapping_time)]],
                    dim=-1,
                )
            S_chunk = semantic_fn(chunk)
            if traversed_time == 0:
                S_alt_list.append(S_chunk)
            else:
                S_alt_list.append(S_chunk[:, 50 * overlapping_time :])
            buffer = chunk[:, -16000 * overlapping_time :]
            traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
        S_alt = torch.cat(S_alt_list, dim=1)

    ori_waves_16k = torchaudio.functional.resample(ref_wf, sr, 16000)
    S_ori = semantic_fn(ori_waves_16k)

    # mel
    mel = mel_fn(src_wf.float())
    mel2 = mel_fn(ref_wf.float())

    target_lengths = torch.LongTensor([int(mel.size(2) * float(length_adjust))]).to(mel.device)
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

    # style
    feat2 = torchaudio.compliance.kaldi.fbank(
        ori_waves_16k,
        num_mel_bins=80,
        dither=0,
        sample_frequency=16000,
    )
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = campplus_model(feat2.unsqueeze(0))

    pitch_shift = 0.0

    if f0_condition:
        F0_ori = f0_fn(ori_waves_16k[0], thred=0.03)
        F0_alt = f0_fn(converted_waves_16k[0], thred=0.03)

        F0_ori = torch.from_numpy(F0_ori).to(device)[None]
        F0_alt = torch.from_numpy(F0_alt).to(device)[None]

        voiced_F0_ori = F0_ori[F0_ori > 1]
        voiced_F0_alt = F0_alt[F0_alt > 1]

        shifted_f0_alt = torch.exp(torch.log(F0_alt + 1e-5))

        shifted_f0_alt, pitch_shift = preprocess_voice_conversion(
            voiced_f0_ori=voiced_F0_ori,
            voiced_f0_alt=voiced_F0_alt,
            shifted_f0_alt=shifted_f0_alt,
            enable_adaptive=True,
            max_shift_semitones=24,
            forch_pitch_shift=forch_pitch_shift,
        )

        #print(f"[YingMusicSVC] automatic pitch shift = {pitch_shift} semitones")
    else:
        F0_ori = None
        shifted_f0_alt = None

    # length regulation
    cond, _, _, _, _, style_cond = model.length_regulator(
        S_alt,
        ylens=target_lengths,
        n_quantizers=3,
        f0=shifted_f0_alt,
        style=style2,
        return_style_residual=True,
    )

    prompt_condition, _, _, _, _, style_prompt = model.length_regulator(
        S_ori,
        ylens=target2_lengths,
        n_quantizers=3,
        f0=F0_ori,
        style=style2,
        return_style_residual=True,
    )

    max_source_window = max_context_window - mel2.size(2)

    processed_frames = 0
    generated_wave_chunks = []

    while processed_frames < cond.size(1):
        chunk_cond = cond[:, processed_frames : processed_frames + max_source_window]
        is_last_chunk = processed_frames + max_source_window >= cond.size(1)

        cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)

        if use_style_residual:
            chunk_style_cond = style_cond[:, processed_frames : processed_frames + max_source_window]
            cat_style_cond = torch.cat([style_prompt, chunk_style_cond], dim=1)
        else:
            cat_style_cond = None

        amp_dtype = torch.float16 if (fp16 and device.type == "cuda") else torch.float32
        with torch.autocast(device_type=device.type, dtype=amp_dtype):
            vc_target = model.cfm.inference(
                cat_condition,
                torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
                mel2,
                style2,
                None,
                int(diffusion_steps),
                inference_cfg_rate=float(inference_cfg_rate),
                style_r=cat_style_cond,
            )
            vc_target = vc_target[:, :, mel2.size(-1) :]

        vc_wave = vocoder_fn(vc_target.float()).squeeze()[None, :]

        if processed_frames == 0:
            if is_last_chunk:
                generated_wave_chunks.append(vc_wave[0].cpu().numpy())
                break
            generated_wave_chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len
        elif is_last_chunk:
            output_wave = _crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
            generated_wave_chunks.append(output_wave)
            processed_frames += vc_target.size(2) - overlap_frame_len
            break
        else:
            output_wave = _crossfade(
                previous_chunk.cpu().numpy(),
                vc_wave[0, :-overlap_wave_len].cpu().numpy(),
                overlap_wave_len,
            )
            generated_wave_chunks.append(output_wave)
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len

    out_wave = torch.tensor(np.concatenate(generated_wave_chunks))[None, :].float()

    time_vc_end = time.time()
    rtf = (time_vc_end - time_vc_start) / out_wave.size(-1) * sr
    #print(f"[YingMusicSVC] RTF={rtf:.4f}")

    return out_wave, sr, float(pitch_shift), rtf


# ---------------------------------------------------------------------
# ComfyUI Nodes
# ---------------------------------------------------------------------
class YingMusicSVC_LoadModels:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                #"checkpoint": (folder_paths.get_filename_list("checkpoints"), {"default": "YingMusic-SVC-full.pt"}),
                #"config": (folder_paths.get_filename_list("configs"), {"default": "yingmusic-svc.yaml"}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
            },
            "optional": {
                "fp16": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("YMSVC_BUNDLE", "STRING")
    RETURN_NAMES = ("model_bundle", "metrics")
    FUNCTION = "load"
    CATEGORY = "Audio/SVC"

    #def load(self, checkpoint, config, device, fp16):
    def load(self, device, fp16):
        t0 = time.time()

        #ckpt_path = folder_paths.get_full_path("checkpoints", checkpoint)
        #cfg_path = folder_paths.get_full_path("configs", config)
        ckpt_path = str(models_dir / "YingMusic-SVC-full.pt")
        cfg_path = folder_paths.get_full_path("configs", "yingmusic-svc.yaml")
        #print(f"--> ckpt_path: {ckpt_path}, cfg_path: {cfg_path}")

        fp16 = _str2bool(fp16)
        if device == "cuda":
            if not torch.cuda.is_available():
                print("[YingMusicSVC] CUDA not available, fallback to CPU")
                dev = torch.device("cpu")
            else:
                dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")

        cache_key = (ckpt_path, cfg_path, str(dev), fp16)
        if cache_key in _MODEL_CACHE:
            return (_MODEL_CACHE[cache_key],)

        bundle = load_models_api(ckpt_path, cfg_path, dev, fp16)
        _MODEL_CACHE[cache_key] = bundle

        d = {
            "ckpt_path": ckpt_path,
            "cfg_path": cfg_path,
            "device": device,
            "fp16": fp16,
            "elapsed": round(time.time() - t0, 2),
        }

        metrics = json.dumps(d, indent=2, ensure_ascii=False)
        return (bundle, metrics)


class YingMusicSVC_AudioFromURL:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                #"checkpoint": (folder_paths.get_filename_list("checkpoints"), {"default": "YingMusic-SVC-full.pt"}),
                #"config": (folder_paths.get_filename_list("configs"), {"default": "yingmusic-svc.yaml"}),
                "url": ("STRING",),
            },
            "optional": {
                "timeout_sec": ("INT", {"default": 10}),
                "max_seconds": ("FLOAT", {"default": 0}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "load"
    CATEGORY = "Audio/SVC"

    #def load(self, checkpoint, config, device, fp16):
    def load(self, url, timeout_sec=10, max_seconds=0.0):
        r = requests.get(url, timeout=timeout_sec) # headers=headers
        r.raise_for_status()
        data = io.BytesIO(r.content)

        wav, sr = sf.read(data, dtype="float32", always_2d=True)
        if max_seconds and max_seconds > 0:
            max_samples = int(round(max_seconds * sr))
            if max_samples < 1:
                raise ValueError(f"max_seconds too small -> max_samples={max_samples}")

            cur_samples = wav.shape[0]

            if cur_samples > max_samples: # 截断
                wav = wav[:max_samples, :]

        wav = wav.T  # (C, T)
        audio = torch.from_numpy(wav).unsqueeze(0)  # (1, C, T)

        audio_dict = { "waveform": audio, "sample_rate": int(sr) }
        return (audio_dict,)


class YingMusicSVC_VoiceConvert:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_bundle": ("YMSVC_BUNDLE",),
                "input_vocals": ("AUDIO",),
                "ref_vocals": ("AUDIO",),
                "diffusion_steps": ("INT", {"default": 30, "min": 1, "max": 200}),
                #"length_adjust": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.01}),
                "inference_cfg_rate": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01}),
                "f0_condition": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "instrumental_audio": ("AUDIO",),
                "semi_tone_shift": ("INT", {"default": 0, "min": -24, "max": 24}),
                "vocal_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.01}),
                "instrumental_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.01}),
                "save_debug_wav": ("BOOLEAN", {"default": False}),
                "fp16": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIO", "STRING")
    RETURN_NAMES = ("vocals", "audio", "metrics")
    FUNCTION = "run"
    CATEGORY = "Audio/SVC"

    def run(
        self,
        model_bundle,
        input_vocals,
        ref_vocals,
        diffusion_steps,
        inference_cfg_rate,
        f0_condition,
        fp16,

        instrumental_audio=None,
        semi_tone_shift=0,
        vocal_gain=1.0,
        instrumental_gain=1.0,
        save_debug_wav=False,
    ):
        # resolve device from model weights
        # take one param to detect device
        model = model_bundle[0]
        some_key = next(iter(model.keys()))
        dev = next(model[some_key].parameters()).device

        # if user doesn't want shift, pass None for automatic sandhi behavior
        semi = None if semi_tone_shift == 0 else int(semi_tone_shift)

        out_wave, out_sr, pitch_shift, rtf = run_vc(
            input_vocals_dict=input_vocals,
            ref_vocals_dict=ref_vocals,
            model_bundle=model_bundle,
            device=dev,
            diffusion_steps=diffusion_steps,
            length_adjust=1.0,
            inference_cfg_rate=inference_cfg_rate,
            f0_condition=bool(f0_condition),
            semi_tone_shift=semi,
            fp16=bool(fp16),
        )

        out_audio = _mono_wave_to_audio_dict(out_wave, out_sr)

        if instrumental_audio is not None:
            acc_wf, acc_sr = _audio_dict_to_mono_wave(instrumental_audio)  # [1, T]
            if acc_sr != out_sr:
                acc_wf = torchaudio.functional.resample(acc_wf, acc_sr, out_sr)

            acc_wf = acc_wf.to(out_wave.device)
            mixed_wave = _mix_waves(
                out_wave, acc_wf, vocal_gain=vocal_gain, acc_gain=instrumental_gain,
            )

            mixed_audio = _mono_wave_to_audio_dict(mixed_wave, out_sr)
        else:
            acc_wf = None
            mixed_audio  = { "waveform": torch.zeros(1, 1, 1), "sample_rate": 44100 }

        # Optional: save debug wav + optional instrumental post
        if save_debug_wav:
            out_dir = os.path.join(folder_paths.get_output_directory(), "YingMusicSVC")
            ts = int(time.time() * 1000)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"vc_{pitch_shift:.2f}.{ts}.wav")
            torchaudio.save(out_path, out_wave.cpu(), out_sr)
            #print(f"[YingMusicSVC] saved: {out_path}")

            if instrumental_audio is not None: # instrumental_audio is not None
                acc_path = os.path.join(out_dir, f"instrumental.{ts}.wav")
                torchaudio.save(acc_path, acc_wf.cpu(), out_sr)
                out2_path = os.path.join(out_dir, f"mixed_{pitch_shift:.2f}.{ts}.wav")

                try:
                    echo_then_reverb_save(out_path, out2_path, acc_path)
                    #print(f"[YingMusicSVC] instrumental saved: {out2_path}")
                except Exception as e:
                    print(f"[YingMusicSVC] instrumental post failed: {e}")

        metrics = {
            "params": {
                "pitch_shift": round(pitch_shift, 3),
                "diffusion_steps": diffusion_steps,
                "inference_cfg_rate": inference_cfg_rate,
            },
            "pitch_shift": pitch_shift,
            "rtf": round(rtf, 3),
        }

        return (out_audio, mixed_audio, json.dumps(metrics, indent=2, ensure_ascii=False))

# default torch checkpoint: ~/.cache/torch/hub/checkpoints/
class YingMusicSVC_AudioSeparator:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "model_name": (["htdemucs", "htdemucs_ft"], {"default": "htdemucs"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("vocals", "instructmental")
    FUNCTION = "run"
    CATEGORY = "Audio/SVC"

    def run(self, audio, model_name):
        waveform = audio["waveform"]
        #print("waveform shape:", audio["waveform"].shape)

        if waveform.ndim == 2:            # [C, T] -> [1, C, T]
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim == 3:
            pass                          # 已经是 [B, C, T]，别再 unsqueeze
        elif waveform.ndim == 4:
            waveform = waveform.squeeze() # 常见情况：多了一个 1 维，尽量压掉
            if waveform.ndim == 2:
                waveform = waveform.unsqueeze(0)  # [C,T] -> [1,C,T]
            elif waveform.ndim != 3:
                raise ValueError(f"Unexpected waveform shape after squeeze: {waveform.shape}")
        else:
            raise ValueError(f"Unexpected waveform ndim: {waveform.ndim}, shape={waveform.shape}")

        sr = audio["sample_rate"]
        device = "cuda" if torch.cuda.is_available() else "cpu"

        old_val = os.environ.get("TORCH_HOME")
        os.environ["TORCH_HOME"] = os.path.join(folder_paths.models_dir, "torch")
        model = get_model(model_name).to(device)
        if old_val:
            os.environ["TORCH_HOME"] = old_val
        model.eval()

        with torch.no_grad():
            sources = apply_model(
                model,
                waveform.to(device),  # [1, C, T]
                device=device,
                split=True,
                overlap=0.25,
            )[0]

        # Demucs 标准顺序: drums, bass, other, vocals
        vocals = sources[3].cpu()
        instrumental = (sources[0] + sources[1] + sources[2]).cpu()

        return (
            { "waveform": vocals, "sample_rate": sr },
            { "waveform": instrumental, "sample_rate": sr },
        )

# ---------------------------------------------------------------------
# Node registration
# ---------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "YingMusicSVC_LoadModels": YingMusicSVC_LoadModels,
    "YingMusicSVC_VoiceConvert": YingMusicSVC_VoiceConvert,
    "YingMusicSVC_AudioSeparator": YingMusicSVC_AudioSeparator,
    "YingMusicSVC_AudioFromURL": YingMusicSVC_AudioFromURL,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YingMusicSVC_LoadModels": "LoadModels",
    "YingMusicSVC_VoiceConvert": "VoiceConvert",
    "YingMusicSVC_AudioSeparator": "AudioSeparator",
    "YingMusicSVC_AudioFromURL": "AudioFromURL",
}
