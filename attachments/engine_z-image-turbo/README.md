# The engine of «z-image-turbo»

The optimized engine of the tutorial, the same code we measured. It runs the nodes of the ComfyUI you already have,
without its window: every part of the model is loaded once for a whole group of pictures, not once per picture.

## Use

1. Install ComfyUI and put the model files in its folders:
   - `z_image_turbo_bf16.safetensors` in `models/diffusion_models`
   - `qwen_3_4b.safetensors` in `models/text_encoders`
   - `ae.safetensors` in `models/vae`
2. Keep this folder next to `launcher_z-image-turbo.py`.
3. Write one prompt per line in `prompts_z-image-turbo.txt` and run `python launcher_z-image-turbo.py`.

If ComfyUI is not found, add `--comfyui <folder with main.py>`.

## Where it was tried

Tried by us on Windows with an AMD card only. On other systems it uses the normal, slower way to read the model files,
and there we have not tried it.

## Licence

GPL-3.0 (file `LICENSE`): the engine loads the code of ComfyUI, which has this licence.

## Files

- `comfy_runtime.py`
- `deferred_load.py`
- `disk_read.py`
- `gguf_stream.py`
- `lora_extra.py`
- `pipelines.py`
- `run_batch.py`
- `safetensors_header.py`
- `stream_loader.py`
