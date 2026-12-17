# gguf_stream.py - streamed loading for GGUF diffusion models (ComfyUI-GGUF): the quantized blocks go from the file to the
#   card in big sequential reads and stay quantized (same GGMLTensor format ComfyUI-GGUF uses); RAM stays low and, since
#   the "offload place" is the card, unloading drops the model instead of copying 15 GB into RAM.
# Depends on: stream_loader.py, safetensors_header.py (Entry), ComfyUI + custom_nodes/ComfyUI-GGUF (gguf, loader.GGMLTensor),
#   comfy_runtime.py. Used by: bench_gguf.py, qwen_image_runner.py.
import contextlib
import sys
import time

import torch

import safetensors_header as sh
import stream_loader

STATS = {"bytes": 0, "seconds": 0.0}
SMALL_BYTES = 64 * 1024


def _gguf_nodes_module():
    import nodes
    return sys.modules[nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"].__module__]


def _streamed(original, device):
    def loader(path, handle_prefix="model.diffusion_model.", is_text_model=False):
        import gguf
        sd, extra = original(path, handle_prefix=handle_prefix, is_text_model=is_text_model)  # lazy: nothing read yet
        tensor_class = type(next(v for v in sd.values() if hasattr(v, "tensor_type")))
        where = {t.name: (int(t.data_offset), int(t.n_bytes), tuple(t.data.shape)) for t in gguf.GGUFReader(path).tensors}
        entries, raw_shapes = [], {}
        for key, value in sd.items():
            if not hasattr(value, "tensor_type"):
                continue  # small tensors ComfyUI-GGUF already turned into plain floats (1-D BF16)
            name = key if key in where else (handle_prefix or "") + key
            start, size, raw_shape = where[name]
            if size < SMALL_BYTES:
                continue  # tiny or empty markers (e.g. __index_timestep_zero__) stay as they are; the sampler moves them
            entries.append(sh.Entry(key, torch.uint8, (size,), start, start + size))
            raw_shapes[key] = raw_shape
        received = {}
        start_time = time.perf_counter()
        stream_loader.stream_to_card(path, entries, received.update, device=device, group=lambda name: name)
        STATS["seconds"] += time.perf_counter() - start_time
        STATS["bytes"] += sum(e.end - e.start for e in entries)
        for entry in entries:
            old = sd[entry.name]
            raw = received.pop(entry.name).view(-1).view(old.dtype).reshape(raw_shapes[entry.name] if old.dtype == torch.uint8 else old.tensor_shape)  # quantized: stored layout
            new = tensor_class(raw, tensor_type=old.tensor_type, tensor_shape=old.tensor_shape)
            if getattr(old, "is_largest_weight", False):
                new.is_largest_weight = True
            sd[entry.name] = new
        return sd, extra
    return loader


@contextlib.contextmanager
def streamed_gguf():
    import comfy.model_management as mm
    module = _gguf_nodes_module()
    original = module.gguf_sd_loader
    module.gguf_sd_loader = _streamed(original, mm.get_torch_device())
    try:
        yield STATS
    finally:
        module.gguf_sd_loader = original


def load_gguf_unet(file_name, streamed=True):
    """UnetLoaderGGUF with streamed weights; the model's offload place is the card (free_card drops it, no RAM copy)."""
    import comfy_runtime as rt
    if not streamed:
        return rt.call_node("UnetLoaderGGUF", unet_name=file_name)[0]
    with streamed_gguf():
        model = rt.call_node("UnetLoaderGGUF", unet_name=file_name)[0]
    model.offload_device = model.load_device
    return model
