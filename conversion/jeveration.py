from __future__ import annotations

import argparse
import json

from pathlib import Path
from typing import Any, Iterable, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, ModelBase, gguf, logger
from .qwen import Qwen3_5TextModel

# Jeveration: text to image in one pass of Qwen3.5-4B, https://github.com/Carol-lyh/Jeveration
#
# The checkpoint folder holds jeveration.pt, decoder512.pt and, for image editing, source_decoder512.pt. The public models
# it builds on are read from its subfolders (base, tatitok, clip) or downloaded.
#
#   python convert_hf_to_gguf.py <folder> --outtype q8_0       the backbone with the LoRA merged, for -m
#   python -m conversion.jeveration <folder> image.gguf        image head, decoder and CLIP text tower, for --image-model
#   python convert_hf_to_gguf.py <folder>/base --mmproj        vision encoder that reads the picture to edit, for --mmproj

BACKBONE  = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
TATITOK   = ("turkeyju/tokenizer_tatitok_bl128_vq", "7650d466a955c754265d20e57513518a4e049f00")
CLIP_TEXT = ("timm/vit_large_patch14_clip_336.openai", "81e38efc4637de5023b10e75a7f9bd1c6fa6b010")

MASK_PROB, STATE_NOISE = 0.6, 0.1
HEAD_N_HEAD, DEC_N_HEAD, CLIP_N_HEAD = 16, 16, 12
MAX_PROMPT_TOKENS = 128


def _part(dir_model: Path, sub: str, source: tuple[str, str], patterns: list[str]) -> Path:
    if (dir_model / sub).is_dir():
        return dir_model / sub
    from huggingface_hub import snapshot_download
    logger.info(f"gguf: downloading {source[0]}")
    return Path(snapshot_download(source[0], revision=source[1], allow_patterns=patterns))


def _dir_base(dir_model: Path) -> Path:
    return _part(dir_model, "base", BACKBONE, ["*.json", "*.jinja", "*.safetensors", "*.txt"])


@ModelBase.register_hparams_loader(lambda dir_model: (dir_model / "jeveration.pt").is_file())
def _load_jeveration_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected Jeveration checkpoint")
    with open(_dir_base(dir_model) / "config.json", encoding="utf-8") as f:
        hparams = json.load(f)
    hparams["architectures"] = ["JeverationModel"]
    return hparams


@ModelBase.register("JeverationModel")
@ModelBase.example("linlinlinlinsdada/Jeveration")
class JeverationModel(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35
    no_mtp = True

    def __init__(self, dir_model: Path, *args, **kwargs):
        super().__init__(_dir_base(dir_model), *args, **kwargs)
        self.dir_model_card = dir_model
        # "layers.0.mlp.up_proj.weight" -> {"A": tensor, "B": tensor}; alpha = rank, so the scale is 1
        self.lora: dict[str, dict[str, Tensor]] = {}
        for name, tensor in torch.load(dir_model / "jeveration.pt", map_location="cpu", mmap=True, weights_only=True)["ema"].items():
            if name.startswith("lm."):
                base_name, _, part = name[len("lm."):].partition(".lora_")
                assert part in ("A", "B"), f"unexpected backbone tensor: {name}"
                self.lora.setdefault(base_name + ".weight", {})[part] = tensor
        self.lora_merged: set[str] = set()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        key = name[name.index("layers."):] if "layers." in name else name
        if (lora := self.lora.get(key)) is not None:
            assert set(lora) == {"A", "B"} and data_torch.shape == (lora["B"].shape[0], lora["A"].shape[1])
            data_torch = data_torch.float() + LazyTorchTensor.from_eager(lora["B"].float() @ lora["A"].float())
            self.lora_merged.add(key)
        yield from super().modify_tensors(data_torch, name, bid)

    def prepare_tensors(self):
        super().prepare_tensors()
        if len(self.lora_merged) != len(self.lora):
            raise ValueError(f"only {len(self.lora_merged)} of {len(self.lora)} LoRA tensors were merged into the backbone")


def write_image_model(dir_model: Path, fname_out: Path, f32: bool) -> None:
    from safetensors import safe_open

    writer = gguf.GGUFWriter(fname_out, "jeveration-image")
    writer.add_name("Jeveration image model")

    def add(name: str, t: Tensor, full: bool = False) -> None:
        # the matrices of the linear layers are F16, everything else stays F32
        t = t.detach().float().contiguous()
        half = not full and not f32 and t.ndim == 2 and name.endswith(".weight")
        if half and t.abs().max() > 65504:
            raise ValueError(f"{name} does not fit F16")
        writer.add_tensor(name, t.numpy().astype(np.float16 if half else np.float32))

    ck = torch.load(dir_model / "jeveration.pt", map_location="cpu", mmap=True, weights_only=True)
    n_layer: dict[str, int] = {}

    def count(kind: str, il: str) -> None:
        n_layer[kind] = max(n_layer.get(kind, 0), int(il) + 1)

    for name, t in ck["ema"].items():
        if name.startswith(("lm.", "dense_")):
            continue
        if name.startswith("head.blocks."):
            count("head", name.split(".")[2])
        name = name.replace(".net.", ".")
        if name.startswith("head."):
            add(name, t)
        else:
            add("inp." + name if name.startswith(("z_", "mask_emb", "t_mlp", "h_mlp")) else "head." + name, t)

    dir_titok = _part(dir_model, "tatitok", TATITOK, ["config.json", "model.safetensors"])
    with open(dir_titok / "config.json", encoding="utf-8") as f:
        vq = json.load(f)["model"]["vq_model"]
    if vq["is_legacy"] or vq["use_l2_norm"] or vq["vit_dec_model_size"] != "large":
        raise ValueError("unexpected TA-TiTok variant")
    with safe_open(dir_titok / "model.safetensors", "pt") as f:
        codebook = f.get_tensor("quantize.embedding.weight").float()
    assert codebook.shape == (vq["codebook_size"], vq["token_size"])
    add("dec.codebook", codebook, full=True)
    # the scale the generator works in; half precision first, as in training
    mean, std = ck["lat_mean"].float().view(1, -1), ck["lat_std"].float().view(1, -1)
    add("inp.codebook", (codebook.half().float() - mean) / std, full=True)

    dec = torch.load(dir_model / "decoder512.pt", map_location="cpu", mmap=True, weights_only=True)
    dec = dict(dec.get("ema_plain", dec))
    if (path := dir_model / "source_decoder512.pt").is_file():
        # the same decoder with a branch that reads the source picture of an edit
        src = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        src = src.get("ema_plain", src)
        if any(name not in src or not torch.equal(src[name], t) for name, t in dec.items()):
            raise ValueError("the two decoders do not share their weights")
        dec.update({name: t for name, t in src.items() if name.startswith("cond_")})
    for name, t in dec.items():
        if name.startswith("transformer."):
            count("dec", name.split(".")[1])
            name = name.replace("in_proj_weight", "in_proj.weight").replace("in_proj_bias", "in_proj.bias")
        if name == "ffn.0.weight":
            t = t.flatten(1) # a 1x1 convolution
        if name == "mask_token":
            t = t.reshape(1, -1)
        add("dec." + name, t, full=name.startswith("conv_out"))
    patch = vq["vit_dec_patch_size"]
    n_grid = round((dec["positional_embedding"].shape[0] - 1) ** 0.5)

    dir_clip = _part(dir_model, "clip", CLIP_TEXT, ["open_clip_model.safetensors", "vocab.json", "merges.txt"])
    with safe_open(dir_clip / "open_clip_model.safetensors", "pt") as f:
        for name in f.keys():
            if name.startswith(("visual.", "logit_", "text_projection", "attn_mask")):
                continue
            if name.startswith("transformer.resblocks."):
                count("clip", name.split(".")[2])
            out = name.replace("transformer.resblocks.", "blk.").replace("in_proj_weight", "in_proj.weight").replace("in_proj_bias", "in_proj.bias")
            add("clip." + out, f.get_tensor(name))
    with open(dir_clip / "vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    tokens = [t for t, _ in sorted(vocab.items(), key=lambda x: x[1])]
    assert [vocab[t] for t in tokens] == list(range(len(tokens)))
    with open(dir_clip / "merges.txt", encoding="utf-8") as f:
        merges = [m for m in f.read().split("\n")[1:] if m]
    writer.add_token_list(tokens)
    writer.add_token_merges(merges)

    for key, val in {
        "n_code": vq["num_latent_tokens"], "patch_size": patch, "n_grid": n_grid, "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "head.n_layer": n_layer["head"], "head.n_head": HEAD_N_HEAD, "decoder.n_layer": n_layer["dec"],
        "decoder.n_head": DEC_N_HEAD, "clip.n_layer": n_layer["clip"], "clip.n_head": CLIP_N_HEAD,
    }.items():
        writer.add_uint32("jeveration-image." + key, val)
    writer.add_float32("jeveration-image.mask_prob", MASK_PROB)
    writer.add_float32("jeveration-image.state_noise", STATE_NOISE)
    writer.add_string("jeveration-image.prompt_template", "Generate an image: {prompt}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="write the image head, decoder and CLIP text tower of a Jeveration checkpoint")
    parser.add_argument("model", type=Path, help="folder with jeveration.pt and decoder512.pt")
    parser.add_argument("outfile", type=Path)
    parser.add_argument("--f32", action="store_true", help="keep every tensor in F32")
    args = parser.parse_args()
    write_image_model(args.model, args.outfile, args.f32)
