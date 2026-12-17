# comfy_runtime.py - loads the code of an installed ComfyUI as a library inside this process, without its server.
# Depends on: a ComfyUI folder named by the environment variable COMFY_ROOT. Used by: pipelines.py, run_batch.py, gguf_stream.py.
# call_node("Name", **inputs) runs one node exactly as the ComfyUI graph would and returns its outputs tuple.
import asyncio
import os
import sys
from pathlib import Path

COMFY_ROOT = Path(os.environ["COMFY_ROOT"])
os.environ.setdefault("PYTHONUTF8", "1")

WANTED_FLAGS = ("--disable-api-nodes", "--disable-pinned-memory", "--disable-triton-backend")
NEEDED_EXTRAS = ("nodes_latent.py", "nodes_cfg.py", "nodes_model_advanced.py", "nodes_post_processing.py", "nodes_qwen.py", "nodes_sd3.py")
_loaded = False


def known_flags():
    """Only the flags this version of ComfyUI has: an unknown one would stop it."""
    text = (COMFY_ROOT / "comfy" / "cli_args.py").read_text(encoding="utf-8")
    return [flag for flag in WANTED_FLAGS if f'"{flag}"' in text]


def boot(extra_args=None):
    """Imports ComfyUI once. Memory is handled by pipelines.Engine: one model part at a time."""
    global _loaded
    if _loaded:
        return
    sys.path.insert(0, str(COMFY_ROOT))
    os.chdir(COMFY_ROOT)
    sys.argv = [sys.argv[0]] + known_flags() + list(extra_args or [])
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes
    for name in NEEDED_EXTRAS:   # only the extra nodes the engine uses: loading all of them is slow
        if (COMFY_ROOT / "comfy_extras" / name).exists():
            asyncio.run(nodes.load_custom_node(str(COMFY_ROOT / "comfy_extras" / name), module_parent="comfy_extras"))
    gguf = COMFY_ROOT / "custom_nodes" / "ComfyUI-GGUF"   # optional: only for .gguf models
    if gguf.exists():
        asyncio.run(nodes.load_custom_node(str(gguf)))
    _loaded = True


def call_node(class_name, **inputs):
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS[class_name]
    if hasattr(cls, "define_schema"):   # V3 node: classmethod execute -> NodeOutput
        out = cls.execute(**inputs)
        return out.result if hasattr(out, "result") else out
    out = getattr(cls(), cls.FUNCTION)(**inputs)
    return out["result"] if isinstance(out, dict) else out
