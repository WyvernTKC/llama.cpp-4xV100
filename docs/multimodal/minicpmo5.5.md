## MiniCPM-o 5.5

MiniCPM-o 5.5 reads text, images, video and audio, and it answers with text or speech. Audio input, speech output and the two-way voice conversation of `llama-server` are supported.

### Prepare models and code

Download [MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) PyTorch model from huggingface to "MiniCPM-o-5_5" folder.

The language model is a Qwen3.5 MoE tower stored under `llm.*`; the vision tower is the same stack as MiniCPM-V 4.6/4.7: a SigLIP encoder, a window-attention `vit_merger` inserted at layer 6 and a final `DownsampleMLP` merger. In the checkpoint `config.json` the architecture is `MiniCPMO`, with `vision_config` describing the SigLIP tower and `preprocessor_config.json` carrying `scale_resolution` and `max_slice_nums`.

### Build llama.cpp

If there are differences in usage, please refer to the official build [documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

Clone llama.cpp:
```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
```

Build llama.cpp using `CMake`:
```bash
cmake -B build
cmake --build build --config Release
```


### Usage of MiniCPM-o 5.5

MiniCPM-o 5.5 is converted directly through `convert_hf_to_gguf.py`. The same script is invoked twice on the original Hugging Face directory: once to produce the language-model GGUF and once with `--mmproj` to produce the multimodal projector GGUF.

```bash
# language model
python ./convert_hf_to_gguf.py ../MiniCPM-o-5_5 --outfile ../MiniCPM-o-5_5/ggml-model-f16.gguf

# multimodal projector (vision tower, audio encoder, speech output)
python ./convert_hf_to_gguf.py ../MiniCPM-o-5_5 --mmproj --outfile ../MiniCPM-o-5_5/mmproj-model-f16.gguf

# optional: quantize to Q4_K_M
./build/bin/llama-quantize ../MiniCPM-o-5_5/ggml-model-f16.gguf ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf Q4_K_M
```

The default projector merges 16x (4x4 patches into one token). To keep 4x more visual tokens, copy the model dir and set `"downsample_mode": "4x"` in the copy's `preprocessor_config.json` before running the `--mmproj` conversion; the loader reads `clip.vision.projector.scale_factor` to pick the graph.

The projector holds the audio encoder (Whisper with attention over chunks of 1 s) and the speech output: the speech LM of the checkpoint, and the S3 tokenizer, the CAMPPlus speaker encoder, the flow matching DiT and the HiFT vocoder of its `assets/token2wav_causal_vocoder` (or `token2wav`) folder. Two of them are ONNX files, so the conversion needs `pip install onnx`. Without that folder the projector has no speech output. The clips `ref_audio_en.wav` and `ref_audio_zh.wav` of the checkpoint become the voices `default` and `chinese`.

The vision part uses the `minicpmo5_5` projector type and the same image preprocessing, canvas M-RoPE layout and prompt markers (`<image_id>`, `<image>`, `</image>`, `<slice>`, `</slice>`) as MiniCPM-V 4.7.

The canvas layout keeps the KV cache position in slot t and puts the image time coordinate in slot z, so the text model GGUF must set `rope.section_order = zyxt` (for example `qwen35moe.rope.section_order = zyxt`). The text conversion writes it automatically.

Inference on Linux or Mac
```bash
# run in single-turn mode
./build/bin/llama-mtmd-cli -m ../MiniCPM-o-5_5/ggml-model-f16.gguf --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf -c 4096 --jinja --image xx.jpg -p "What is in the image?"

# run in conversation mode
./build/bin/llama-mtmd-cli -m ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf --jinja

# ask about an audio file
./build/bin/llama-mtmd-cli -m ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf --jinja --audio xx.wav -p "What is said in the audio?"

# read a text aloud
./build/bin/llama-tts -m ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf -mm ../MiniCPM-o-5_5/mmproj-model-f16.gguf -p "Hello, how are you today?" -o out.wav
```

### Voice in llama-server

```bash
./build/bin/llama-server -m ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf --jinja --reasoning off
```

`--reasoning off` makes the model answer directly. Without it the model thinks before it answers a chat request, which makes `/v1/audio/transcriptions` unreliable. Voice conversations never use thinking. `llama-mtmd-cli` has no such option, there the model thinks first.

- `/v1/chat/completions` takes `input_audio` content, `/v1/audio/transcriptions` transcribes a file
- `/v1/audio/speech` and `/tts` read a text aloud, see [MiniCPM-o in the TTS docs](tts.md#minicpm-o) for the voices and options
- `/v1/realtime` holds a voice conversation, by default a two-way one: the model listens all the time and decides by itself when to speak and when to stop. It takes a system prompt and can call tools while it listens. See [Full duplex](../../tools/server/README.md#full-duplex)

Not supported yet: images or video inside a two-way conversation.
