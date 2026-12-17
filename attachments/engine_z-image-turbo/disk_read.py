# disk_read.py - measures how fast a model file can be read: raw from the disk (Windows cache bypassed) or through the cache.
# Depends on: ctypes (Windows kernel32). Used by: bench_load.py. No GPU, no torch.
import ctypes
import time
from ctypes import wintypes

GENERIC_READ = 0x80000000
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
MEM_COMMIT_RESERVE = 0x3000
MEM_RELEASE = 0x8000
PAGE_READWRITE = 0x04

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateFileW.restype = wintypes.HANDLE
_k32.VirtualAlloc.restype = ctypes.c_void_p
_k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
_k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
_k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]


def read_speed(path, block_mb=64, bypass_cache=True, limit_bytes=None):
    """Reads the file sequentially in big blocks; returns (GB read, seconds, GB/s).
    bypass_cache=True opens it unbuffered, so the number is the disk itself even if the file is in the Windows cache."""
    flags = FILE_FLAG_NO_BUFFERING if bypass_cache else FILE_FLAG_SEQUENTIAL_SCAN
    handle = _k32.CreateFileW(str(path), GENERIC_READ, 1, None, OPEN_EXISTING, flags, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        raise OSError(ctypes.get_last_error(), f"cannot open {path}")
    size = block_mb * 1024 * 1024
    buffer = _k32.VirtualAlloc(None, size, MEM_COMMIT_RESERVE, PAGE_READWRITE)  # page aligned, as unbuffered I/O needs
    got = wintypes.DWORD(0)
    total = 0
    start = time.perf_counter()
    try:
        while limit_bytes is None or total < limit_bytes:
            if not _k32.ReadFile(handle, buffer, size, ctypes.byref(got), None):
                raise OSError(ctypes.get_last_error(), "ReadFile failed")
            if got.value == 0:
                break
            total += got.value
    finally:
        _k32.VirtualFree(buffer, 0, MEM_RELEASE)
        _k32.CloseHandle(handle)
    seconds = time.perf_counter() - start
    return round(total / 1e9, 2), round(seconds, 2), round(total / 1e9 / seconds, 2)


def read_range(path, start, length, block_mb=16, bypass_cache=True):
    """Reads [start, start+length) (start and length multiples of 4096 when bypassing the cache)."""
    flags = FILE_FLAG_NO_BUFFERING if bypass_cache else FILE_FLAG_SEQUENTIAL_SCAN
    handle = _k32.CreateFileW(str(path), GENERIC_READ, 1, None, OPEN_EXISTING, flags, None)
    size = block_mb * 1024 * 1024
    buffer = _k32.VirtualAlloc(None, size, MEM_COMMIT_RESERVE, PAGE_READWRITE)
    got = wintypes.DWORD(0)
    _k32.SetFilePointerEx(handle, ctypes.c_longlong(start), None, 0)
    done = 0
    try:
        while done < length:
            if not _k32.ReadFile(handle, buffer, size, ctypes.byref(got), None) or got.value == 0:
                break
            done += got.value
    finally:
        _k32.VirtualFree(buffer, 0, MEM_RELEASE)
        _k32.CloseHandle(handle)
    return done


def parallel_read_speed(path, threads=4, block_mb=16, bypass_cache=True):
    """Several readers on separate stripes at once (an NVMe disk needs many requests in flight to reach full speed)."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    total = os.path.getsize(path)
    stripe = -(-total // threads // 4096) * 4096
    start = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        done = sum(pool.map(lambda i: read_range(path, i * stripe, min(stripe, total - i * stripe), block_mb, bypass_cache),
                            range(threads)))
    seconds = time.perf_counter() - start
    return round(done / 1e9, 2), round(seconds, 2), round(done / 1e9 / seconds, 2)


if __name__ == "__main__":
    import sys
    for file_path in sys.argv[1:]:
        print(file_path, "disk 1 reader:", read_speed(file_path))
        for count in (2, 4, 8):
            print(f"  disk {count} readers:", parallel_read_speed(file_path, count))
        print("  cache path 1 reader:", read_speed(file_path, bypass_cache=False))
