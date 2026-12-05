"""CPU worker defaults for the independent validation experiment jobs."""

import os


def available_memory_bytes() -> int | None:
    """Account for Windows committed-memory limits as well as physical RAM."""
    if os.name != "nt":
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            return None
    import ctypes
    from ctypes import wintypes

    class PerformanceInformation(ctypes.Structure):
        _fields_ = (
            [("cb", wintypes.DWORD)]
            + [
                (name, ctypes.c_size_t)
                for name in (
                    "CommitTotal",
                    "CommitLimit",
                    "CommitPeak",
                    "PhysicalTotal",
                    "PhysicalAvailable",
                    "SystemCache",
                    "KernelTotal",
                    "KernelPaged",
                    "KernelNonpaged",
                    "PageSize",
                )
            ]
            + [(name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")]
        )

    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
        return None
    return min(info.PhysicalAvailable, info.CommitLimit - info.CommitTotal) * info.PageSize


def cpu_workers() -> int:
    """Bound parallel fits by CPU threads and currently available memory."""
    cpu_limit = min(24, max(1, (os.cpu_count() or 1) - 4))
    available = available_memory_bytes()
    if available is None:
        return min(8, cpu_limit)
    # A loaded torch/pandas worker uses about 3 GiB on the development cohort.
    memory_limit = max(1, int((available - 6 * 1024**3) // (3 * 1024**3)))
    return min(cpu_limit, memory_limit)
