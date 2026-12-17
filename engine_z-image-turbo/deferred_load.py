# deferred_load.py - makes ComfyUI's own loaders (diffusion model, CLIPLoader, VAELoader) read .safetensors files with
#   stream_loader: the loader sees placeholder tensors, builds the model as usual, and when it calls load_state_dict the
#   real weights are streamed from disk to the card in small batches and handed to the original load_state_dict.
# Depends on: safetensors_header.py, stream_loader.py, torch, ComfyUI (comfy.utils). Used by: fast_engine.py, bench_load.py.
import contextlib
import time

import torch
from torch.nn.modules.module import _IncompatibleKeys

import safetensors_header as sh
import stream_loader

STATS = {"bytes": 0, "seconds": 0.0}
SMALL_BYTES = 64 * 1024


class StreamingNotPossible(RuntimeError):
    """The loader transformed a weight before loading it: the stock loader must be used for this file."""


@contextlib.contextmanager
def streamed_files(bypass_cache=False, chunk_mb=32, batch_mb=512):
    import comfy.utils
    registry = {}  # id(placeholder) -> (path, Entry)
    original_load_file = comfy.utils.load_torch_file
    original_load_state = torch.nn.Module.load_state_dict

    def load_torch_file(ckpt, safe_load=False, device=None, return_metadata=False):
        if not str(ckpt).lower().endswith((".safetensors", ".sft")):
            return original_load_file(ckpt, safe_load=safe_load, device=device, return_metadata=return_metadata)
        entries, metadata = sh.read_header(ckpt)
        sd = sh.meta_state_dict(entries)
        small = [e.name for e in entries if e.end - e.start <= SMALL_BYTES]
        if small:  # scales and other tiny values: real tensors, since loaders may read them (e.g. .item()) before loading
            import safetensors
            with safetensors.safe_open(str(ckpt), framework="pt", device="cpu") as fh:
                sd.update({name: fh.get_tensor(name) for name in small})
        for entry in entries:
            if entry.name not in small:
                registry[id(sd[entry.name])] = (str(ckpt), entry, sd[entry.name])  # keep the object alive: ids stay unique
        return (sd, metadata or None) if return_metadata else sd

    def load_state_dict(module, state_dict, strict=True, assign=False):
        streamed = {k: registry[id(v)] for k, v in state_dict.items() if id(v) in registry}
        if not streamed:
            return original_load_state(module, state_dict, strict=strict, assign=assign)
        foreign_meta = [k for k, v in state_dict.items() if id(v) not in registry and getattr(v, "is_meta", False)]
        if foreign_meta:
            raise StreamingNotPossible(f"{len(foreign_meta)} weights changed before loading, e.g. {foreign_meta[0]}")
        missing, unexpected = None, set()

        plain_by_layer = {}  # small real values (e.g. fp8 scales) go in the same call as their layer's weight
        for k, v in state_dict.items():
            if k not in streamed:
                plain_by_layer.setdefault(k.rsplit(".", 1)[0], {})[k] = v

        def feed(part):
            # Each layer is loaded on its own submodule: a load_state_dict on the whole model would also visit the
            # layers absent from this batch, and ComfyUI's quantized layers reset their weight to None when absent.
            nonlocal missing
            missing = missing or set()
            for layer in {k.rsplit(".", 1)[0] if "." in k else "" for k in part}:
                piece = {k: v for k, v in part.items() if (k.rsplit(".", 1)[0] if "." in k else "") == layer}
                piece.update(plain_by_layer.pop(layer, {}))
                try:
                    target = module.get_submodule(layer) if layer else module
                except AttributeError:
                    target = None
                cut = len(layer) + 1 if layer else 0
                if target is None:
                    unexpected.update(piece)
                    continue
                if list(target.children()):  # own parameters of a layer that has sub-layers: load only those
                    errors, own_missing, own_unexpected = [], [], []
                    target._load_from_state_dict({k[cut:]: v for k, v in piece.items()}, "", {"assign_to_params_buffers": assign}, False,
                                                 own_missing, own_unexpected, errors)
                    if errors:
                        raise RuntimeError("; ".join(errors[:3]))
                    unexpected.update((layer + "." if layer else "") + k for k in own_unexpected)
                    continue
                result = original_load_state(target, {k[cut:]: v for k, v in piece.items()}, strict=False, assign=assign)
                missing.update((layer + "." if layer else "") + k for k in result.missing_keys)
                unexpected.update((layer + "." if layer else "") + k for k in result.unexpected_keys)

        by_file = {}
        for key, (path, entry, _) in streamed.items():
            by_file.setdefault(path, {}).setdefault(entry.name, (entry, []))[1].append(key)
        device = next((p.device for p in module.parameters() if p.device.type != "meta"), torch.device("cuda"))
        for path, wanted in by_file.items():
            start = time.perf_counter()
            stream_loader.stream_to_card(
                path, [entry for entry, _ in wanted.values()],
                lambda batch: feed({key: tensor for name, tensor in batch.items() for key in wanted[name][1]}),
                device=device, chunk_mb=chunk_mb, batch_mb=batch_mb, bypass_cache=bypass_cache)
            STATS["seconds"] += time.perf_counter() - start
            STATS["bytes"] += sum(entry.end - entry.start for entry, _ in wanted.values())
        leftover = {k: v for layer in plain_by_layer.values() for k, v in layer.items()}
        if leftover:
            feed(leftover)
        result = _IncompatibleKeys(sorted(missing or ()), sorted(unexpected))
        if strict and (result.missing_keys or result.unexpected_keys):
            raise RuntimeError(f"load_state_dict: missing {result.missing_keys[:3]}, unexpected {result.unexpected_keys[:3]}")
        return result

    comfy.utils.load_torch_file = load_torch_file
    torch.nn.Module.load_state_dict = load_state_dict
    try:
        yield STATS
    finally:
        comfy.utils.load_torch_file = original_load_file
        torch.nn.Module.load_state_dict = original_load_state
        registry.clear()


def load_with_fallback(loader, free_card, **stream_options):
    """Runs loader() with streaming; if the file cannot be streamed, frees the card and runs the stock loader."""
    try:
        with streamed_files(**stream_options):
            return loader(), "streamed"
    except (StreamingNotPossible, NotImplementedError, RuntimeError) as err:
        if not isinstance(err, StreamingNotPossible) and "meta" not in str(err):
            raise
        free_card()
        return loader(), f"stock ({err})"
