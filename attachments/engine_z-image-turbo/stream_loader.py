# stream_loader.py - reads chosen tensors of a .safetensors file in big sequential blocks through a small ring of reusable pinned buffers
#   and copies them straight to the card; hands them over in small batches (never the whole file in RAM or twice on the card).
# Depends on: disk_read.py (kernel32 handles), safetensors_header.py, torch. Used by: deferred_load.py.
import ctypes
from ctypes import wintypes

import torch

import disk_read as dr

ALIGN = 4096  # unbuffered reads need sector-aligned offsets and sizes


class _File:
    def __init__(self, path, bypass_cache):
        flags = dr.FILE_FLAG_NO_BUFFERING if bypass_cache else dr.FILE_FLAG_SEQUENTIAL_SCAN
        self.handle = dr._k32.CreateFileW(str(path), dr.GENERIC_READ, 1, None, dr.OPEN_EXISTING, flags, None)
        if self.handle in (None, wintypes.HANDLE(-1).value):
            raise OSError(ctypes.get_last_error(), f"cannot open {path}")

    def read_at(self, offset, pointer, size):
        dr._k32.SetFilePointerEx(self.handle, ctypes.c_longlong(offset), None, 0)
        got = wintypes.DWORD(0)
        if not dr._k32.ReadFile(self.handle, ctypes.c_void_p(pointer), size, ctypes.byref(got), None):
            raise OSError(ctypes.get_last_error(), "ReadFile failed")
        return got.value

    def close(self):
        dr._k32.CloseHandle(self.handle)


def _aligned_pinned(size):
    """Pinned host buffer on a 4096-byte boundary. Pinned RAM shows up as the card's "shared memory" (watched by the
    guard), and the allocator rounds sizes up to powers of two: keep size a power of two and no padding."""
    buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    if buffer.data_ptr() % ALIGN:
        raise RuntimeError("pinned buffer not page aligned: use bypass_cache=False")
    return buffer


def _spans(entries, chunk):
    """Aligned read windows covering the entries; neighbours closer than one chunk are read in one go."""
    spans = []
    for e in entries:
        start, end = e.start // ALIGN * ALIGN, -(-e.end // ALIGN) * ALIGN
        if spans and start <= spans[-1][1] + chunk:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return spans


def _jobs(entries, chunk):
    """(file position, bytes to read) for every block, in file order."""
    jobs = []
    for span_start, span_end in _spans(entries, chunk):
        for position in range(span_start, span_end, chunk):
            jobs.append((position, min(chunk, span_end - position)))
    return jobs


def stream_to_card(path, entries, on_batch, device="cuda", chunk_mb=32, batch_mb=512, group=None, bypass_cache=False,
                   readers=2):
    """entries: safetensors_header.Entry list (any subset). on_batch(dict name -> card tensor) is called with groups of
    finished tensors of about batch_mb; tensors with the same group(name) always land in the same batch.
    `readers` blocks are read ahead in parallel (an NVMe disk needs several requests in flight) while the card copies."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    group = group or (lambda name: name.rsplit(".", 1)[0])
    empty = {e.name: torch.empty(e.shape, dtype=e.dtype, device=device) for e in entries if e.end == e.start}
    entries = sorted((e for e in entries if e.end > e.start), key=lambda e: e.start)  # empty ones need no reading
    chunk = chunk_mb * 1024 * 1024
    ring = readers + 2
    buffers = [_aligned_pinned(chunk) for _ in range(ring)]
    events = [None] * ring
    jobs = _jobs(entries, chunk)
    local, handles = threading.local(), []

    def read(index):
        if not hasattr(local, "file"):
            local.file = _File(path, bypass_cache)
            handles.append(local.file)
        position, wanted = jobs[index]
        return local.file.read_at(position, buffers[index % ring].data_ptr(), wanted)

    targets = {}  # tensors being filled, as raw bytes on the card
    batch, batch_bytes, cursor, futures = {}, 0, 0, {}
    pool = ThreadPoolExecutor(readers)

    def submit(index):
        if index < len(jobs) and index not in futures:
            slot = index % ring
            if events[slot] is not None:
                events[slot].synchronize()  # the card has finished copying out of this buffer
            futures[index] = pool.submit(read, index)

    try:
        for index in range(readers):
            submit(index)
        for index, (position, wanted) in enumerate(jobs):
            submit(index + readers)
            got = futures.pop(index).result()
            buffer = buffers[index % ring]
            window_end = position + got
            while cursor < len(entries) and entries[cursor].start < window_end:
                entry = entries[cursor]
                target = targets.get(entry.name)
                if target is None:
                    target = targets[entry.name] = torch.empty(entry.end - entry.start, dtype=torch.uint8, device=device)
                low, high = max(entry.start, position), min(entry.end, window_end)
                if high > low:
                    target[low - entry.start:high - entry.start].copy_(buffer[low - position:high - position], non_blocking=True)
                if entry.end > window_end:
                    break  # continues in the next block
                tensor = targets.pop(entry.name)
                batch[entry.name] = tensor.view(entry.dtype).reshape(entry.shape) if entry.end > entry.start else \
                    torch.empty(entry.shape, dtype=entry.dtype, device=device)
                batch_bytes += entry.end - entry.start
                cursor += 1
                following = entries[cursor] if cursor < len(entries) else None
                if batch_bytes >= batch_mb * 1024 * 1024 and (following is None or group(following.name) != group(entry.name)):
                    on_batch(batch)
                    batch, batch_bytes = {}, 0
            events[index % ring] = torch.cuda.Event()
            events[index % ring].record()
        if cursor < len(entries):
            raise OSError(f"file ended before {entries[cursor].name}")
        batch.update(empty)
        if batch:
            on_batch(batch)
        torch.cuda.synchronize()
    finally:
        pool.shutdown(wait=True)
        for handle in handles:
            handle.close()
        del buffers
        torch._C._host_emptyCache()  # give the pinned RAM back at once
