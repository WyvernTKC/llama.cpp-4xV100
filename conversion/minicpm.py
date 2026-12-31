from __future__ import annotations

import json
import re
import wave
from typing import Any, Callable, Iterable, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from pathlib import Path
    from torch import Tensor

from .base import MmprojModel, ModelBase, TextModel, gguf, logger

from .llama import LlamaModel
from .qwen import Qwen3_5TextModel


@ModelBase.register("MiniCPMForCausalLM")
@ModelBase.example("openbmb/MiniCPM-2B-sft-bf16")
class MiniCPMModel(TextModel):
    model_arch = gguf.MODEL_ARCH.MINICPM

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        embedding_scale = float(self.hparams["scale_emb"])
        self.gguf_writer.add_embedding_scale(embedding_scale)
        logger.info(f"gguf: (minicpm) embedding_scale = {embedding_scale}")
        residual_scale = self.hparams["scale_depth"] / self.hparams["num_hidden_layers"] ** 0.5
        self.gguf_writer.add_residual_scale(residual_scale)
        logger.info(f"gguf: (minicpm) residual_scale = {residual_scale}")
        logit_scale = self.hparams["hidden_size"] / self.hparams["dim_model_base"]
        self.gguf_writer.add_logit_scale(logit_scale)
        logger.info(f"gguf: (minicpm) logit_scale = {logit_scale}")

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        rope_dims = self.hparams["hidden_size"] // self.hparams["num_attention_heads"]

        long_factors = self.rope_parameters.get('long_factor')
        short_factors = self.rope_parameters.get('short_factor')
        if long_factors or short_factors:
            if long_factors is None or short_factors is None:
                raise KeyError('Missing the required key rope_scaling.long_factor or rope_scaling_short_factor')

            if len(long_factors) != len(short_factors) or len(long_factors) != rope_dims / 2:
                raise ValueError(f'The length of rope long and short factors must be {rope_dims / 2}')

            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_LONG), torch.tensor(long_factors, dtype=torch.float32))
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_SHORT), torch.tensor(short_factors, dtype=torch.float32))

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        n_head = self.hparams["num_attention_heads"]
        n_kv_head = self.hparams.get("num_key_value_heads")

        # HF models permute some of the tensors, so we need to undo that
        if name.endswith(("q_proj.weight")):
            data_torch = LlamaModel.permute(data_torch, n_head, n_head)
        if name.endswith(("k_proj.weight")):
            data_torch = LlamaModel.permute(data_torch, n_head, n_kv_head)

        yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("MiniCPM5MoEForCausalLM", "MiniCPM5MoeForCausalLM")
class MiniCPM5MoEModel(TextModel):
    model_arch = gguf.MODEL_ARCH.MINICPM5_MOE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.hparams.get("use_gated_attention", False):
            raise ValueError("MiniCPM5 MoE requires gated attention")
        self._experts: list[dict[str, Tensor]] = [{} for _ in range(self.block_count)]

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_vocab_size(self.hparams["vocab_size"])
        head_dim = self.hparams.get("head_dim", self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
        self.gguf_writer.add_rope_dimension_count(head_dim)
        self.gguf_writer.add_expert_feed_forward_length(self.hparams["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_count(self.hparams["n_shared_experts"])
        n_dense_lead = self.hparams.get("first_k_dense_replace", 0)
        if (mlp_layer_types := self.hparams.get("mlp_layer_types")) is not None:
            n_dense_lead = next((i for i, t in enumerate(mlp_layer_types) if t != "dense"), len(mlp_layer_types))
        self.gguf_writer.add_leading_dense_block_count(n_dense_lead)
        self.gguf_writer.add_expert_weights_norm(self.hparams.get("norm_topk_prob", True))
        self.gguf_writer.add_expert_weights_scale(self.hparams["routed_scaling_factor"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith("self_attn.q_proj.weight"):
            n_head = self.hparams["num_attention_heads"]
            head_dim = self.hparams.get("head_dim", self.hparams["hidden_size"] // n_head)
            # Each HF head stores its query rows followed by its gate rows.
            query, gate = data_torch.reshape(n_head, 2 * head_dim, -1).chunk(2, dim=1)
            query = query.reshape(n_head * head_dim, -1)
            gate = gate.reshape(n_head * head_dim, -1)
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid), query
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_GATE, bid), gate
            return

        if ".mlp.experts." in name:
            n_experts = self.hparams["n_routed_experts"]
            assert bid is not None
            self._experts[bid][name] = data_torch
            if len(self._experts[bid]) == n_experts * 3:
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    tensors = [
                        self._experts[bid].pop(f"model.layers.{bid}.mlp.experts.{eid}.{projection}.weight")
                        for eid in range(n_experts)
                    ]
                    merged = torch.stack(tensors, dim=0)
                    yield from super().modify_tensors(merged, f"model.layers.{bid}.mlp.experts.{projection}.weight", bid)
            return

        yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("MiniCPM3ForCausalLM")
@ModelBase.example("openbmb/MiniCPM3-4B")
class MiniCPM3Model(TextModel):
    model_arch = gguf.MODEL_ARCH.MINICPM3

    def set_gguf_parameters(self):
        hparams = self.hparams

        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_context_length(hparams["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hparams["hidden_size"])
        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_feed_forward_length(hparams["intermediate_size"])
        self.gguf_writer.add_head_count(hparams["num_attention_heads"])
        self.gguf_writer.add_head_count_kv(hparams["num_key_value_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(hparams["rms_norm_eps"])
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        if "q_lora_rank" in hparams and hparams["q_lora_rank"] is not None:
            self.gguf_writer.add_q_lora_rank(hparams["q_lora_rank"])
        self.gguf_writer.add_kv_lora_rank(hparams["kv_lora_rank"])
        self.gguf_writer.add_key_length(hparams["qk_nope_head_dim"] + hparams["qk_rope_head_dim"])
        self.gguf_writer.add_rope_dimension_count(hparams["qk_rope_head_dim"])

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        long_factors = self.rope_parameters.get('long_factor')
        short_factors = self.rope_parameters.get('short_factor')
        if long_factors or short_factors:
            rope_dims = self.hparams["qk_rope_head_dim"]

            if long_factors is None or short_factors is None:
                raise KeyError('Missing the required key rope_scaling.long_factor or rope_scaling_short_factor')

            if len(long_factors) != len(short_factors) or len(long_factors) != rope_dims / 2:
                raise ValueError(f'The length of rope long and short factors must be {rope_dims / 2}')

            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_LONG), torch.tensor(long_factors, dtype=torch.float32))
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_SHORT), torch.tensor(short_factors, dtype=torch.float32))

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def _reverse_hf_permute(self, weights: Tensor, n_head: int, n_kv_head: int | None = None) -> Tensor:
        if n_kv_head is not None and n_head != n_kv_head:
            n_head //= n_kv_head

        return (
            weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
            .swapaxes(1, 2)
            .reshape(weights.shape)
        )


# MiniCPM-V 4.6: text tower is Qwen3.5 (linear+full hybrid attention) wrapped under
# `model.language_model.*`; vision tower is SigLIP + a window-attention ViT merger
# + a final DownsampleMLP merger. The same HF arch is registered twice below: once as
# the LM (text mode) and once as the mmproj (vision mode), mirroring the Qwen3-VL setup.

@ModelBase.register("MiniCPMV4_6ForConditionalGeneration")
@ModelBase.example("openbmb/MiniCPM-V-4_6")
class MiniCPMV4_6TextModel(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        if name.startswith("model.merger."):
            return None
        # MTP tensors are not used at inference yet; align with Qwen3Next behaviour
        if name.startswith("mtp"):
            return None

        return super().filter_tensors(item)


@ModelBase.register("MiniCPMV4_6ForConditionalGeneration")
@ModelBase.example("openbmb/MiniCPM-V-4_6")
class MiniCPMV4_6VisionModel(MmprojModel):
    projector_type = gguf.VisionProjectorType.MINICPMV4_6
    # fallback for checkpoints whose preprocessor config omits `scale_resolution`
    default_scale_resolution: int | None = None

    def get_downsample_mode(self) -> str:
        return self.preprocessor_config.get("downsample_mode", "16x")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.downsample_mode = self.get_downsample_mode()
        if self.downsample_mode not in {"4x", "16x"}:
            raise ValueError(f"Unsupported downsample mode: {self.downsample_mode}")
        if self.downsample_mode == "4x":
            self.model_tensors = {
                name: tensor for name, tensor in self.model_tensors.items()
                if ".vit_merger." not in name
            }

        if self.hparams_vision is not None:
            # In MiniCPM-V 4.6 `vision_config.image_size` (980) describes the SigLIP
            # positional embedding bucket grid (70 x 70), while the per-slice processing
            # resolution is the preprocessor's `scale_resolution` (typically 448).
            # The mmproj loader in tools/mtmd/mtmd-model.cpp consumes `clip.vision.image_size`
            # as the slice size and warmup resolution, so report `scale_resolution` there
            # to match the upstream MiniCPMV4_6ImageProcessorPil slicing rules.
            scale_resolution = self.preprocessor_config.get(
                "scale_resolution", self.default_scale_resolution)
            if scale_resolution is not None:
                self.hparams_vision["image_size"] = int(scale_resolution)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None

        # projector type string is consumed by projector_type_from_string() in tools/mtmd/mtmd-impl.h
        if self.has_audio_encoder:
            self.gguf_writer.add_clip_vision_projector_type(self.projector_type)
        else:
            self.gguf_writer.add_clip_projector_type(self.projector_type)

        self.gguf_writer.add_vision_projector_scale_factor(
            2 if self.downsample_mode == "4x" else 4)

        max_slice_nums = self.preprocessor_config.get("max_slice_nums")
        if max_slice_nums is not None:
            self.gguf_writer.add_vision_max_slice_nums(int(max_slice_nums))

        # borrow wa_layer_indexes for vit_merger insertion point
        insert_layer_id = int(self.global_config.get(
            "insert_layer_id", self.hparams_vision.get("insert_layer_id", 6)))
        self.gguf_writer.add_vision_wa_layer_indexes([insert_layer_id])

        # SigLIP vision body uses gelu_pytorch_tanh, which matches ggml_gelu (tanh approx).
        self.gguf_writer.add_vision_use_gelu(True)
        self.gguf_writer.add_vision_attention_layernorm_eps(
            self.hparams_vision.get("layer_norm_eps", 1e-6))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        # lm_head / MTP -> belong to the LM file
        if name.startswith(("lm_head.", "mtp")):
            return None

        return super().filter_tensors(item)


# MiniCPM-V 4.7 shares the v4.6 stack: the same Qwen3.5 text tower (MoE variant when the checkpoint says so) and the same SigLIP + vit_merger + merger vision tower.

@ModelBase.register("MiniCPMV4_7ForConditionalGeneration")
@ModelBase.example("openbmb/MiniCPM-V-4.7")
class MiniCPMV4_7TextModel(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        # mtmd puts the time of the image canvas in slot z, slot t stays the KV cache position
        self.gguf_writer.add_rope_section_order(gguf.RopeSectionOrder.ZYXT)

    def __init__(self, dir_model, ftype, fname_out, *, hparams: dict | None = None, **kwargs):
        if hparams is None:
            hparams = ModelBase.load_hparams(dir_model, is_mistral_format=False)
        text_config = hparams.get("text_config", {})
        if text_config.get("model_type") == "qwen3_5_moe_text":
            self.model_arch = gguf.MODEL_ARCH.QWEN35MOE
        else:
            self.model_arch = gguf.MODEL_ARCH.QWEN35
        super().__init__(dir_model, ftype, fname_out, hparams=hparams, **kwargs)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        # MTP tensors are not used yet
        if name.startswith("mtp"):
            return None

        return super().filter_tensors(item)


@ModelBase.register("MiniCPMV4_7ForConditionalGeneration")
@ModelBase.example("openbmb/MiniCPM-V-4.7")
class MiniCPMV4_7VisionModel(MiniCPMV4_6VisionModel):
    projector_type = gguf.VisionProjectorType.MINICPMV4_7
    # MiniCPMV4_7ImageProcessorPil default
    default_scale_resolution = 448
    # rows of v.tok_embd_sep, the order must match mtmd_suffix_rows() in tools/mtmd/mtmd-impl.h
    tok_embd_sep = ["</image>", "<slice>", "</slice>", "\n"]

    def get_downsample_mode(self) -> str:
        # 4.7 moved downsample_mode to the model config; preprocessor value takes priority
        return self.preprocessor_config.get(
            "downsample_mode", self.global_config.get("downsample_mode", "16x"))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        # keep the text tok_embd, the separator rows are taken from it in modify_tensors
        if item[0] == "model.language_model.embed_tokens.weight":
            return item
        return super().filter_tensors(item)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "model.language_model.embed_tokens.weight":
            # the tile separators are text tokens; clip appends their embeddings so that one chunk holds the whole image
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.dir_model)
            assert tokenizer is not None
            ids = []
            for text in self.tok_embd_sep:
                tok = tokenizer.encode(text, add_special_tokens=False)
                if len(tok) != 1:
                    raise ValueError(f"separator {text!r} must be a single token, got {tok}")
                ids.append(tok[0])
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_TOK_EMBD_SEP, suffix=""), data_torch[ids]
            return
        yield from super().modify_tensors(data_torch, name, bid)


# MiniCPM-OCR 1.0: the 4.6 stack with model_type minicpm_ocr.

@ModelBase.register("MiniCPMOcrForConditionalGeneration")
@ModelBase.example("openbmb/MiniCPM-OCR-1.0")
class MiniCPMOCR1_0TextModel(MiniCPMV4_6TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35
    no_mtp = True


@ModelBase.register("MiniCPMOcrForConditionalGeneration")
@ModelBase.example("openbmb/MiniCPM-OCR-1.0")
class MiniCPMOCR1_0VisionModel(MiniCPMV4_6VisionModel):
    projector_type = gguf.VisionProjectorType.MINICPM_OCR_1_0


# MiniCPM-o 5.5 shares the v4.7 stack: Qwen3.5 MoE under `llm.`, the same SigLIP + vit_merger + merger vision tower, and the 4.7 canvas layout.

@ModelBase.register("MiniCPMO")
@ModelBase.example("openbmb/MiniCPM-o-5_5")
class MiniCPMO5_5TextModel(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35MOE
    no_mtp = True  # the checkpoint has no MTP weights

    def get_vocab_base(self) -> tuple[list[str], list[int], str]:
        tokens: list[str] = []
        toktypes: list[int] = []

        from transformers import PreTrainedTokenizerFast

        # tokenizer_config.json names a remote-code MiniCPMOTokenizerFast class that only wraps
        # Qwen2TokenizerFast; the bundled tokenizer.json carries the full vocab, so load it directly
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(self.dir_model / "tokenizer.json"))
        assert tokenizer is not None
        vocab_size = self.hparams.get("vocab_size", len(tokenizer.vocab))
        assert max(tokenizer.vocab.values()) < vocab_size

        tokpre = self.get_vocab_base_pre(tokenizer)

        reverse_vocab = {id_: encoded_tok for encoded_tok, id_ in tokenizer.vocab.items()}
        added_vocab = tokenizer.get_added_vocab()
        added_tokens_decoder = tokenizer.added_tokens_decoder

        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
            else:
                token: str = reverse_vocab[i]
                if token in added_vocab:
                    # The tokenizer in llama.cpp assumes the CONTROL and USER_DEFINED tokens are pre-normalized.
                    # To avoid unexpected issues - we make sure to normalize non-normalized tokens
                    if not added_tokens_decoder[i].normalized:
                        previous_token = token
                        token = tokenizer.decode(tokenizer.encode(token, add_special_tokens=False))  # ty: ignore[invalid-assignment]
                        if previous_token != token:
                            logger.info(f"{repr(previous_token)} is encoded and decoded back to {repr(token)} using PreTrainedTokenizerFast")

                    if added_tokens_decoder[i].special or self.does_token_look_special(token):
                        toktypes.append(gguf.TokenType.CONTROL)
                    else:
                        # NOTE: this was added for Gemma.
                        # Encoding and decoding the tokens above isn't sufficient for this case.
                        token = token.replace(b"\xe2\x96\x81".decode("utf-8"), " ")  # pre-normalize user-defined spaces
                        toktypes.append(gguf.TokenType.USER_DEFINED)
                else:
                    toktypes.append(gguf.TokenType.NORMAL)
                tokens.append(token)

        return tokens, toktypes, tokpre

    def __init__(self, dir_model, *args, **kwargs):
        hparams = kwargs.pop("hparams", None)
        if hparams is None:
            hparams = ModelBase.load_hparams(dir_model, self.is_mistral_format)
        if hparams.get("text_model_type") == "qwen3_5_moe_text":
            self.model_arch = gguf.MODEL_ARCH.QWEN35MOE
        else:
            self.model_arch = gguf.MODEL_ARCH.QWEN35
        super().__init__(dir_model, *args, hparams=hparams, **kwargs)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        # mtmd puts the time of the image canvas in slot z, slot t stays the KV cache position
        self.gguf_writer.add_rope_section_order(gguf.RopeSectionOrder.ZYXT)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if not name.startswith("llm."):
            return None
        return super().filter_tensors((name[len("llm."):], gen))


@ModelBase.register("MiniCPMO")
@ModelBase.example("openbmb/MiniCPM-o-5_5")
class MiniCPMO5_5MmprojModel(MiniCPMV4_6VisionModel):
    # vision: see above; audio: a Whisper encoder with chunked attention, a two layer projector and mean pooling
    # speech: a Llama speech LM over S3 codes, the CosyVoice2 flow encoder with a DiT estimator, a causal HiFT vocoder;
    #   the S3 tokenizer and CAMPPlus read the reference voice
    # ref: get_audio_embedding() and MiniCPMTTS in modeling_minicpmo.py
    projector_type = gguf.VisionProjectorType.MINICPMO5_5
    has_audio_encoder = True
    default_scale_resolution = 448
    # rows of v.tok_embd_sep, the order must match mtmd_suffix_rows() in tools/mtmd/mtmd-impl.h
    tok_embd_sep = ["</image>", "<slice>", "</slice>", "\n"]
    text_embed_name = "llm.model.embed_tokens.weight"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # MiniCPM-o 5.5 preprocessor_config.json uses norm_mean / norm_std
        self.preprocessor_config.setdefault(
            "image_mean", self.preprocessor_config.get("norm_mean", [0.5, 0.5, 0.5]))
        self.preprocessor_config.setdefault(
            "image_std", self.preprocessor_config.get("norm_std", [0.5, 0.5, 0.5]))
        assert self.hparams_audio is not None
        assert not self.hparams_audio.get("scale_embedding") and self.hparams_audio["activation_function"] == "gelu"
        self._gen_wn: dict[str, dict[str, Tensor]] = {}
        self._gen_qkv: dict[str, dict[str, Tensor]] = {}
        # a folder without the vocoder files gives an mmproj without speech output
        self.dir_t2w = next((d for d in (self.dir_model / "assets" / "token2wav_causal_vocoder", self.dir_model / "token2wav")
                             if (d / "flow.pt").is_file()), None)
        if self.dir_t2w is None:
            logger.warning("no token2wav files found, the mmproj will not have speech output")

    def get_audio_config(self) -> dict[str, Any] | None:
        ac = dict(self.global_config["audio_config"])
        ac["hidden_size"] = ac["d_model"]
        ac["intermediate_size"] = ac["encoder_ffn_dim"]
        ac["num_attention_heads"] = ac["encoder_attention_heads"]
        ac["num_hidden_layers"] = ac["encoder_layers"]
        return ac

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_audio is not None
        self.gguf_writer.add_clip_audio_projector_type(gguf.VisionProjectorType.MINICPMO5_5_A)
        self.gguf_writer.add_audio_num_mel_bins(self.hparams_audio["num_mel_bins"])
        self.gguf_writer.add_audio_attention_layernorm_eps(1e-5)  # nn.LayerNorm default
        self.gguf_writer.add_audio_stack_factor(self.global_config["audio_pool_step"])
        # an encoder frame is 20 ms
        self.gguf_writer.add_audio_window_size(int(self.global_config["audio_chunk_length"] * 50))

        if self.dir_t2w is None:
            return
        tc = self.global_config["tts_config"]
        assert tc["num_vq"] == 1 and tc["normalize_projected_hidden"] and tc["attention_type"] == "full_attention", tc
        self.gguf_writer.add_clip_has_gen_audio_encoder(True)
        self.gguf_writer.add_clip_gen_audio_projector_type(gguf.VisionProjectorType.MINICPMO5_5_GEN)
        self.gguf_writer.add_gen_audio_projection_dim(self.n_embd_text)
        self.gguf_writer.add_gen_audio_embedding_length(tc["hidden_size"])
        self.gguf_writer.add_gen_audio_feed_forward_length(tc["intermediate_size"])
        self.gguf_writer.add_gen_audio_block_count(tc["num_hidden_layers"])
        self.gguf_writer.add_gen_audio_head_count(tc["num_attention_heads"])
        self.gguf_writer.add_gen_audio_attention_layernorm_eps(1e-6)  # LlamaConfig default
        self.gguf_writer.add_gen_audio_default_voice("default")

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if new_name.startswith("a.conv1d.") and new_name.endswith(".weight"):
            return gguf.GGMLQuantizationType.F16
        # read on the host
        if new_name.startswith(("a.gen.hift.m_source.", "voice.")):
            return gguf.GGMLQuantizationType.F32
        # the conv ops have no BF16 kernels
        if new_name.startswith(("a.gen.", "a.spk.", "a.s3tok.")):
            return gguf.GGMLQuantizationType.F16 if n_dims >= 2 and new_name.endswith(".weight") else gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    @staticmethod
    def _onnx_weights(path: Path) -> Iterable[tuple[str, Tensor]]:
        # the exporter renames some weights to onnx::<op>_<n>, the path of the node that reads them still has the module name
        import onnx
        graph = onnx.load(str(path)).graph
        init = {t.name: t for t in graph.initializer}
        for node in graph.node:
            module = node.name.strip("/").rsplit("/", 1)[0]
            # nn.Sequential children repeat their parent: layer1/layer1.0, mlp/mlp.0
            module = re.sub(r"(^|/)([^/]+)/\2\.", r"\1\2.", module).replace("/", ".")
            for i, inp in enumerate(node.input):
                if inp not in init:
                    continue
                data = torch.from_numpy(onnx.numpy_helper.to_array(init.pop(inp)).copy())
                if not inp.startswith("onnx::"):
                    yield inp, data
                elif node.op_type == "MatMul":
                    yield module + ".weight", data.T.contiguous()
                else:
                    yield module + (".bias" if i == 2 or node.op_type == "Add" else ".weight"), data

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        yield from super().generate_extra_tensors()
        if self.dir_t2w is None:
            return
        for k, v in torch.load(self.dir_t2w / "flow.pt", map_location="cpu", weights_only=True).items():
            for src, dst in (("encoder.", "a.gen.fenc."), ("decoder.estimator.", "a.gen.dit."), ("", "a.gen.flow.")):
                if k.startswith(src):
                    yield "gen:" + dst + k[len(src):], v
                    break
        for k, v in torch.load(self.dir_t2w / "hift.pt", map_location="cpu", weights_only=True).items():
            yield "gen:a.gen.hift." + k, v

        # CAMPPlus: the export folded these batch norms into the conv before them, an identity norm with the bias replaces them
        for k, v in self._onnx_weights(self.dir_t2w / "campplus.onnx"):
            base = k[:-len(".bias")]
            fused = next((bn for pat, bn in (
                (r"(.*\.|)conv([12])$",         r"\1bn\2"),
                (r"(.*)\.shortcut\.0$",         r"\1.shortcut.1"),
                (r"xvector\.tdnn\.linear$",     r"xvector.tdnn.nonlinear.batchnorm"),
                (r"(.*tdnnd\d+)\.linear1$",     r"\1.nonlinear2.batchnorm"),
                (r"xvector\.transit3\.linear$", r"xvector.out_nonlinear.batchnorm"),
            ) if k.endswith(".bias") and (m := re.match(pat, base)) for bn in (m.expand(bn),)), None)
            if fused is None:
                yield "gen:a.spk." + k, v
                continue
            one = torch.ones_like(v)
            yield f"gen:a.spk.{fused}.running_mean", torch.zeros_like(v)
            yield f"gen:a.spk.{fused}.running_var", one - 1e-5  # the graph adds the eps back
            yield f"gen:a.spk.{fused}.weight", one
            yield f"gen:a.spk.{fused}.bias", v

        # S3 tokenizer, under the names of the chatterbox checkpoint
        for k, v in self._onnx_weights(self.dir_t2w / "speech_tokenizer_v2_25hz.onnx"):
            k = re.sub(r"^blocks\.", "encoder.blocks.", re.sub(r"^conv([12])\.", r"encoder.conv\1.", k))
            k = re.sub(r"^quantizer\.project_in", "quantizer._codebook.project_down", k)
            yield "gen:a.s3tok." + k, v

        # reference voices, mono 16 kHz
        for voice, names in (("default", ("ref_audio_en.wav",)), ("chinese", ("ref_audio_zh.wav",))):
            path = next((p for d in ("assets", "samples") for n in names if (p := self.dir_model / d / n).is_file()), None)
            if path is None:
                logger.warning(f"no clip for the voice {voice}")
                continue
            with wave.open(str(path)) as w:
                assert w.getsampwidth() == 2, path
                rate, n_ch = w.getframerate(), w.getnchannels()
                pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, n_ch).mean(axis=1) / 32768
            if rate != 16000:
                n_out = len(pcm) * 16000 // rate
                pcm = np.fft.irfft(np.fft.rfft(pcm)[:n_out // 2 + 1], n_out) * n_out / len(pcm)
            yield f"gen:voice.{voice}.pcm", torch.from_numpy(pcm.astype(np.float32))

    def _modify_gen(self, data_torch: Tensor, name: str) -> Iterable[tuple[str, Tensor]]:
        # torch weight_norm: weight = g * v / |v| over the dims after the first
        if ".parametrizations.weight.original" in name:
            base = name.split(".parametrizations.")[0]
            wn = self._gen_wn.setdefault(base, {})
            wn[name[-1]] = data_torch
            if len(wn) == 2:
                del self._gen_wn[base]
                g, v = wn["0"].float(), wn["1"].float()
                yield f"{base}.weight", g * v / v.norm(dim=tuple(range(1, v.dim())), keepdim=True)
            return
        # one matmul for q, k and v
        if m := re.match(r"(a\.gen\.dit\.blocks\.\d+\.attn\.|a\.gen\.lm\.blk\.\d+\.attn_)(?:to_)?([qkv])\.(weight|bias)$", name):
            qkv = self._gen_qkv.setdefault(f"{m[1]}qkv.{m[3]}", {})
            qkv[m[2]] = data_torch
            if len(qkv) == 3:
                del self._gen_qkv[f"{m[1]}qkv.{m[3]}"]
                yield f"{m[1]}qkv.{m[3]}", torch.cat([qkv[c] for c in "qkv"])
            return
        # a window of frames [channels, kernel] is one contiguous row for the graph
        if re.match(r"a\.gen\.dit\.blocks\.\d+\.conv\.block\.[16]\.weight$", name):
            data_torch = data_torch.permute(0, 2, 1).contiguous()
        yield name, data_torch

    def prepare_tensors(self):
        super().prepare_tensors()
        if left := sorted(self._gen_wn) + sorted(self._gen_qkv):
            raise ValueError(f"Unprocessed tensors: {left}")

    def get_downsample_mode(self) -> str:
        return self.preprocessor_config.get(
            "downsample_mode", self.global_config.get("downsample_mode", "16x"))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        # keep the text tok_embd, the separator rows are taken from it in modify_tensors
        if name == cls.text_embed_name:
            return item
        # the speaker projector and the projector norms are not used with tts_config.disable_spk_emb and l2_norm
        if name.startswith(("tts.projector_spk", "tts.projector_semantic_norm.", "tts.model.embed_tokens.")):
            return None
        # keep only the vision tower, the final merger, the audio encoder and the speech LM
        if not name.startswith(("vpm.", "resampler.", "apm.", "audio_projection_layer.", "tts.", "gen:")):
            return None
        return item

    def _sep_token_ids(self) -> list[int]:
        with open(self.dir_model / "tokenizer.json", encoding="utf-8") as f:
            tokenizer_json = json.load(f)
        added_tokens = {token["content"]: token["id"] for token in tokenizer_json.get("added_tokens", [])}
        vocab = tokenizer_json.get("model", {}).get("vocab", {})
        ids = []
        for text in self.tok_embd_sep:
            # byte-level BPE spells "\n" as U+010A
            candidates = [text, "\u010a"] if text == "\n" else [text]
            tid = next((added_tokens[c] for c in candidates if c in added_tokens), None)
            if tid is None:
                tid = next((vocab[c] for c in candidates if c in vocab), None)
            if tid is None:
                raise ValueError(f"separator {text!r} not found in tokenizer.json")
            ids.append(tid)
        return ids

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == self.text_embed_name:
            # the tile separators are text tokens; clip appends their embeddings so that one chunk holds the whole image
            yield self.format_tensor_name(gguf.MODEL_TENSOR.V_TOK_EMBD_SEP, suffix=""), data_torch[self._sep_token_ids()]
            return
        if name.startswith("gen:"):
            yield from self._modify_gen(data_torch, name[len("gen:"):])
            return
        if name.startswith("tts."):
            if self.dir_t2w is None:
                return
            name = name[len("tts."):]
            for src, dst in (
                ("emb_text.",                    "token_embd."),
                ("emb_code.0.",                  "code_embd."),
                ("head_code.0.",                 "output."),
                ("projector_semantic.linear",    "proj"),
                ("model.norm.",                  "output_norm."),
                ("model.layers.",                "blk."),
                (".input_layernorm.",            ".ln1."),
                (".post_attention_layernorm.",   ".ln2."),
                (".self_attn.o_proj.",           ".attn_out."),
                (".self_attn.q_proj.",           ".attn_q."),
                (".self_attn.k_proj.",           ".attn_k."),
                (".self_attn.v_proj.",           ".attn_v."),
                (".mlp.gate_proj.",              ".ffn_gate."),
                (".mlp.up_proj.",                ".ffn_up."),
                (".mlp.down_proj.",              ".ffn_down."),
            ):
                name = name.replace(src, dst)
            yield from self._modify_gen(data_torch, "a.gen.lm." + name)
            return
        if name.startswith("audio_projection_layer.linear"):
            idx, suffix = name[len("audio_projection_layer.linear"):].split(".")
            yield self.format_tensor_name(gguf.MODEL_TENSOR.A_MMPROJ, int(idx), suffix=f".{suffix}"), data_torch
            return
        if name.startswith("apm."):
            name = "audio_tower." + name[len("apm."):]
            if name in ("audio_tower.conv1.bias", "audio_tower.conv2.bias"):
                data_torch = data_torch.unsqueeze(-1)
        yield from super().modify_tensors(data_torch, name, bid)
