# lora_extra.py - the recipe's EXTRA LoRAs of one job (e.g. Multiple-angles on Qwen-Edit) put on a CLONE of the loaded model,
#   each with its weight; the base model stays as it was for the next job. Returns how many model keys each LoRA really
#   patched: ComfyUI loads a LoRA made for another model without any error and with 0 keys, so the count goes in the
#   finished job (a «2509 LoRA on the 2511» test is readable there). Same steps as ComfyUI's LoraLoaderModelOnly.
# Depends on: ComfyUI internals (comfy.lora, comfy.utils, folder_paths), imported only when a job has LoRAs.
# Used by: pipelines.py (Engine.generate_many).


def apply(model, loras):
    """(patched clone, [keys patched per LoRA]); with no LoRAs the same model and an empty list."""
    if not loras:
        return model, []
    import comfy.lora
    import comfy.utils
    import folder_paths
    counts = []
    for file_name, weight in loras:
        sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", file_name), safe_load=True)
        patches = comfy.lora.load_lora(sd, comfy.lora.model_lora_keys_unet(model.model, {}), log_missing=False)
        del sd
        model = model.clone()
        counts.append(len(model.add_patches(patches, float(weight))))
    return model, counts

