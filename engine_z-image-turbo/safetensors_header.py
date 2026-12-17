# safetensors_header.py - reads the table of contents of a .safetensors file (names, types, shapes, byte ranges) without the data.
# Depends on: torch (dtype names only). Used by: stream_loader.py, deferred_load.py.
import json
import struct
from dataclasses import dataclass

import torch

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
          "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2, "I64": torch.int64, "I32": torch.int32,
          "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}


@dataclass
class Entry:
    name: str
    dtype: torch.dtype
    shape: tuple
    start: int  # absolute byte offset in the file
    end: int


def read_header(path):
    """Returns (entries sorted by file position, metadata dict)."""
    with open(path, "rb") as fh:
        length = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(length))
    data_start = 8 + length
    metadata = header.pop("__metadata__", None) or {}
    entries = [Entry(name, DTYPES[info["dtype"]], tuple(info["shape"]), data_start + info["data_offsets"][0],
                     data_start + info["data_offsets"][1]) for name, info in header.items()]
    entries.sort(key=lambda e: e.start)
    return entries, metadata


def meta_state_dict(entries):
    """Placeholder tensors (no memory) with the right names, types and shapes: enough for ComfyUI to detect and build a model."""
    return {e.name: torch.empty(e.shape, dtype=e.dtype, device="meta") for e in entries}
