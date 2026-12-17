# lora_extra.py - the LoRAs of one job put on a CLONE of the loaded model, each with its weight; the base model stays as it was for the
#   next job. ComfyUI keeps the original weights aside while a LoRA is applied: here they go to the RAM, because a second copy on the
#   graphics card (where this engine keeps the model) does not fit next to the first one.
# Depends on: ComfyUI (comfy.lora, comfy.utils, folder_paths), torch, imported only when a job has LoRAs. Used by: pipelines.py.


def apply(model, loras):
    """(patched clone, [keys patched per LoRA]); with no LoRAs the same model and an empty list. 0 keys = a LoRA made for another model."""
    if not loras:
        return model, []
    import comfy.lora
    import comfy.utils
    import folder_paths
    import torch
    counts = []
    model = model.clone()
    model.offload_device = torch.device("cpu")
    model.weight_inplace_update = True   # the new weights are written over the old ones: no second set on the card, not even for a moment
    for file_name, weight in loras:
        sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", file_name), safe_load=True)
        patches = comfy.lora.load_lora(sd, comfy.lora.model_lora_keys_unet(model.model, {}), log_missing=False)
        del sd
        counts.append(len(model.add_patches(patches, float(weight))))
        if not counts[-1]:
            print(f"LoRA {file_name}: made for another model, it changes nothing here", flush=True)
    return model, counts
