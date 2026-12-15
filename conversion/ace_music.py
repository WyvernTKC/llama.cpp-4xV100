from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, MmprojModel, gguf
from .qwen import Qwen3_5TextModel

# ACE Music V1 Flash: one directory per component, the root config.json lists them
#   lm/       looped Qwen3.5 language model, converted on its own (qwen35 with the loop keys)
#   drafter/  DSpark draft model, converted on its own with --target-model-dir lm
#   dit/      flow-matching DiT: a caption tower, a lyrics tower and the backbone, all Qwen3.5 layers
#   decoder/  spectral audio decoder (2-D convolutions, then an inverse STFT on the host)
# this mmproj holds the DiT and the decoder (a.gen.ace.*), see tools/mtmd/models/ace-music-gen.cpp

MMPROJ_DIRS = ("dit", "decoder")

# (time stride, frequency stride) of the decoder blocks: the pre-split block, then the seven stream blocks
DECODER_STRIDES = [(1, 1), (2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]

TOWERS = {
    # prefix in the checkpoint -> tower in the GGUF
    "model.transformer.":           "dit",
    "prompt_encoder.transformer.":  "cap",
    "lyrics_encoder.transformer.":  "lyr",
}

LAYER_NAMES = {
    "input_layernorm.weight":           "ln1.weight",
    "post_attention_layernorm.weight":  "ln2.weight",
    "mlp.gate_proj.weight":             "ffn_gate.weight",
    "mlp.up_proj.weight":               "ffn_up.weight",
    "mlp.down_proj.weight":             "ffn_down.weight",
    "self_attn.q_proj.weight":          "attn_q.weight",
    "self_attn.k_proj.weight":          "attn_k.weight",
    "self_attn.v_proj.weight":          "attn_v.weight",
    "self_attn.o_proj.weight":          "attn_out.weight",
    "self_attn.q_norm.weight":          "attn_q_norm.weight",
    "self_attn.k_norm.weight":          "attn_k_norm.weight",
    "linear_attn.in_proj_qkv.weight":   "ssm_qkv.weight",
    "linear_attn.in_proj_z.weight":     "ssm_z.weight",
    "linear_attn.in_proj_a.weight":     "ssm_a.weight",
    "linear_attn.in_proj_b.weight":     "ssm_b.weight",
    "linear_attn.out_proj.weight":      "ssm_out.weight",
    "linear_attn.conv1d.weight":        "ssm_conv.weight",
    "linear_attn.dt_bias":              "ssm_dt.bias",
    "linear_attn.A_log":                "ssm_decay",
    "linear_attn.norm.weight":          "ssm_norm.weight",
    "refiner_key":                      "ref_k",
    "refiner_value":                    "ref_v",
    "refiner_scale":                    "ref_scale",
}

# Qwen3.5 zero-centred RMS norms: stored as 1 + weight, what the graph multiplies by
CENTRED_NORMS = ("ln1.weight", "ln2.weight", "attn_q_norm.weight", "attn_k_norm.weight")

TOP_NAMES = {
    "model.target_proj.weight":                         "target_proj.weight",
    "model.target_proj.bias":                           "target_proj.bias",
    "model.src_proj.weight":                            "src_proj.weight",
    "model.src_proj.bias":                              "src_proj.bias",
    "model.prompt_proj.weight":                         "cap_proj.weight",
    "model.prompt_proj.bias":                           "cap_proj.bias",
    "model.lyric_proj.weight":                          "lyr_proj.weight",
    "model.lyric_proj.bias":                            "lyr_proj.bias",
    "model.flow_head.weight":                           "flow_head.weight",
    "model.flow_head.bias":                             "flow_head.bias",
    "model.t_embed.mlp.0.weight":                       "t_embd.0.weight",
    "model.t_embed.mlp.0.bias":                         "t_embd.0.bias",
    "model.t_embed.mlp.2.weight":                       "t_embd.2.weight",
    "model.t_embed.mlp.2.bias":                         "t_embd.2.bias",
    "model.proj_in.bias":                               "proj_in.bias",
    "model.proj_out.bias":                              "proj_out.bias",
    "model.embeddings.mask_embed.weight":               "mask_embd.weight",
    "model.embeddings.time_embed.weight":               "time_embd.weight",
    "model.embeddings.ace_music_token_embed.weight":    "music_embd.weight",
    "model.embeddings.ace_music_token_proj.weight":     "music_proj.weight",
    "prompt_encoder.embed_tokens.weight":               "cap.embd.weight",
    "lyrics_encoder.embed_tokens.weight":               "lyr.embd.weight",
    "prompt_encoder.norm.weight":                       "cap.norm.weight",
    "lyrics_encoder.norm.weight":                       "lyr.norm.weight",
    "model.final_norm.weight":                          "dit.norm.weight",
}


def _index_dirs(model: ModelBase, dirs: Iterable[str]) -> dict[str, Callable[[], Tensor]]:
    # the names get the component dir as prefix
    root = model.dir_model
    tensors: dict[str, Callable[[], Tensor]] = {}
    try:
        for d in dirs:
            model.dir_model = root / d
            for name, gen in model.index_local_tensors("weights").items():
                tensors[f"{d}.{name}"] = gen
    finally:
        model.dir_model = root
    return tensors


@ModelBase.register("ace-music-v1-flash")
class AceMusicTextModel(Qwen3_5TextModel):
    # the language model of lm/, with its loop
    model_arch = gguf.MODEL_ARCH.QWEN35

    def __init__(self, dir_model: Path, *args, **kwargs):
        kwargs.pop("hparams", None)
        super().__init__(Path(dir_model) / "lm", *args, **kwargs)


@ModelBase.register("ace-music-v1-flash")
class AceMusicMmprojModel(MmprojModel):
    has_vision_encoder = False
    has_audio_encoder = False

    def __init__(self, dir_model: Path, *args, **kwargs):
        kwargs.pop("hparams", None)
        hparams = ModelBase.load_hparams(dir_model, is_mistral_format=False)
        hparams["text_config"] = ModelBase.load_hparams(dir_model / "lm", is_mistral_format=False)
        for d in MMPROJ_DIRS:
            hparams[d] = ModelBase.load_hparams(dir_model / d, is_mistral_format=False)
        super().__init__(dir_model, *args, hparams=hparams, **kwargs)

    def get_audio_config(self) -> dict[str, Any] | None:
        # the generic gen keys describe the backbone of the DiT
        return self.global_config["dit"]["tower"]

    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Tensor]]:
        # the unconditional text embeddings are not needed: generation runs without guidance
        return {name: gen for name, gen in _index_dirs(self, MMPROJ_DIRS).items()
                if name not in ("dit.prompt_null_emb", "dit.lyrics_null_emb")}

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        return item

    def set_gguf_parameters(self):
        hp = self.hparams
        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_clip_has_gen_audio_encoder(True)
        self.gguf_writer.add_clip_gen_audio_projector_type(gguf.VisionProjectorType.ACE_MUSIC_GEN)
        self.gguf_writer.add_gen_audio_projection_dim(self.n_embd_text)
        self.gguf_writer.add_gen_audio_embedding_length(hp["hidden_size"])
        self.gguf_writer.add_gen_audio_feed_forward_length(hp["intermediate_size"])
        self.gguf_writer.add_gen_audio_block_count(hp["num_hidden_layers"])
        self.gguf_writer.add_gen_audio_head_count(hp["num_attention_heads"])
        self.gguf_writer.add_gen_audio_attention_layernorm_eps(hp["rms_norm_eps"])
        # the other DiT and decoder hparams come from the tensor shapes or are hard-coded in tools/mtmd
        sampler = self.global_config["dit"]["sampler"]
        assert sampler["cfg_scale"] == 1.0 and sampler["shift"] == 1.0, "the graph assumes no guidance and no time shift"
        dec = self.global_config["decoder"]
        assert (dec["latent_channels"], dec["fft_size"], dec["hop_size"], dec["samples_per_latent"]) == (128, 4096, 480, 1920)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        # matrices and convolution kernels follow --outtype, the rest stays F32
        f32 = (".bias", "norm.weight", ".alpha", ".inverse_beta", "ssm_conv.weight", "ssm_decay", "ref_scale",
               "mask_embd.weight", "time_embd.weight", "music_embd.weight", "null_vocal", "silence")
        if n_dims < 2 or new_name.endswith(f32):
            return gguf.GGMLQuantizationType.F32
        if new_name.endswith(("ref_k", "ref_v")):
            # read by flash attention as keys and values
            return gguf.GGMLQuantizationType.F16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.startswith("a."):
            # generate_extra_tensors() names them already
            yield (name, data_torch)
            return
        comp, key = name.split(".", 1)
        if comp == "dit":
            yield from self._dit(data_torch, key)
        # the decoder is rewritten in generate_extra_tensors()

    def _dit(self, t: Tensor, key: str) -> Iterable[tuple[str, Tensor]]:
        p = "a.gen.ace"
        for src, tower in TOWERS.items():
            if key.startswith(src + "layers."):
                il, rest = key.removeprefix(src + "layers.").split(".", 1)
                dst = LAYER_NAMES[rest]
                if dst in CENTRED_NORMS:
                    t = 1.0 + t.float()
                elif dst == "ssm_decay":
                    t = -torch.exp(t.float())
                elif dst == "ssm_conv.weight":
                    t = t[:, 0, :].transpose(0, 1) # [taps, channels]
                elif dst in ("ref_k", "ref_v"):
                    # [16, heads * dim] -> [heads, 16, dim]: one block of 16 key rows per head, see the graph
                    head_dim = self._ref_head_dim(src, int(il))
                    t = t.reshape(16, -1, head_dim).permute(1, 0, 2)
                elif dst == "ref_scale":
                    t = t.float().reshape(1)
                yield (f"{p}.{tower}.blk.{il}.{dst}", t)
                return
        if key == "model.proj_in.weight":
            # the part of the noisy latent and the part of the source latent, mask and time embeddings
            n = self.hparams["hidden_size"]
            w = t[:, :, 0]
            yield (f"{p}.proj_in_target.weight", w[:, :n])
            yield (f"{p}.proj_in_static.weight", w[:, n:])
        elif key == "model.proj_out.weight":
            # transposed 1x1 conv = the transposed matrix
            yield (f"{p}.proj_out.weight", t[:, :, 0].transpose(0, 1))
        elif key == "model.vocal_ref_encoder.null_token":
            yield (f"{p}.null_vocal", t.float().reshape(-1))
        elif key == "silence_latents":
            yield (f"{p}.silence", t.float()[0])
        elif key.endswith("norm.weight") and key in TOP_NAMES:
            yield (f"{p}.{TOP_NAMES[key]}", 1.0 + t.float())
        else:
            yield (f"{p}.{TOP_NAMES[key]}", t)

    def _ref_head_dim(self, src: str, il: int) -> int:
        # the refiner reads the rotated query of an attention layer, the post-conv query of a GDN layer
        attn = f"dit.{src}layers.{il}.self_attn.q_proj.weight" in self.model_tensors
        spec = self.global_config["dit"]["tower"]
        return spec["head_dim"] if attn else spec["linear_key_head_dim"]

    def _tensor(self, name: str) -> Tensor:
        # read directly, without the dtype handling of prepare_tensors()
        return self.model_tensors[name]().float()

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # the decoder, every transposed convolution rewritten as a plain one with one output channel per phase,
        # see convert_audio_decoder.py of the reference and build_decoder() of the graph
        def get(key: str) -> Tensor:
            return self._tensor(f"decoder.{key}")

        def conv(key: str) -> Tensor:
            # (out, kernel_time, kernel_freq, in) -> (out, in, kernel_time, kernel_freq)
            return get(key).permute(0, 3, 1, 2).contiguous()

        def axis_taps(stride: int) -> list[tuple[int, list[int]]]:
            # for one axis: (slot, kernel index per tap) of every phase
            if stride == 1:
                return [(0, [2, 1, 0])] # kernel 3, padding 1: the flipped kernel
            pad = stride // 2
            return [((ph + pad) % stride, [ph + pad + stride, ph + pad] if ph < pad else [ph + pad, ph + pad - stride])
                    for ph in range(stride)]

        def upsampling_kernel(w: Tensor, stride: tuple[int, int]) -> Tensor:
            n_out, _, _, n_in = w.shape
            time, freq = axis_taps(stride[0]), axis_taps(stride[1])
            k = torch.empty((n_out * len(time) * len(freq), n_in, len(time[0][1]), len(freq[0][1])), dtype=torch.float32)
            ch = torch.arange(n_out)
            for slot_t, taps_t in time:
                for slot_f, taps_f in freq:
                    rows = slot_f + stride[1] * (slot_t + stride[0] * ch)
                    for it, kt in enumerate(taps_t):
                        for jf, kf in enumerate(taps_f):
                            k[rows, :, it, jf] = w[:, kt, kf, :]
            return k

        p = "a.gen.ace.dec"
        for act in ("act", "act2"):
            yield (f"{p}.bottleneck.{act}.alpha",        get(f"bottleneck_block.{act}.alpha"))
            yield (f"{p}.bottleneck.{act}.inverse_beta", get(f"bottleneck_block.{act}.inverse_beta"))
        for c in ("conv1", "conv2", "shortcut"):
            yield (f"{p}.bottleneck.{c}.weight", get(f"bottleneck_block.{c}.weight"))
            yield (f"{p}.bottleneck.{c}.bias",   get(f"bottleneck_block.{c}.bias"))
        sources = ["pre_split_block"] + [f"decoder_stream.{i}" for i in range(len(DECODER_STRIDES) - 1)]
        for b, (src, stride) in enumerate(zip(sources, DECODER_STRIDES)):
            q = f"{p}.blk.{b}"
            yield (f"{q}.alpha",           get(f"{src}.act.alpha"))
            yield (f"{q}.inverse_beta",    get(f"{src}.act.inverse_beta"))
            yield (f"{q}.conv1.weight",    conv(f"{src}.conv1.weight"))
            yield (f"{q}.conv1.bias",      get(f"{src}.conv1.bias"))
            yield (f"{q}.up.weight",       upsampling_kernel(get(f"{src}.transposed_conv.weight"), stride))
            yield (f"{q}.shortcut.weight", get(f"{src}.projection.weight")[:, :, None, None])
            # the upsampling and the shortcut biases are summed
            yield (f"{q}.bias",            get(f"{src}.transposed_conv.bias") + get(f"{src}.projection.bias"))
        yield (f"{p}.output.weight", conv("output_conv.weight"))
        yield (f"{p}.output.bias",   get("output_conv.bias"))
