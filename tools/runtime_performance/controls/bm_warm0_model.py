"""Default-off per-read lifetime for the private native warm0 option."""
import threading
import bm_warm0

_enabled = False
_installed = False
_reads = 0


def set_enabled(value):
    global _enabled
    assert bm_warm0.state() == 0
    _enabled = bool(value)


def counters():
    return dict(controlled_reads=_reads, **bm_warm0.counters())


def install():
    global _installed
    if _installed:
        return
    import bm_flags
    original = bm_flags.read

    def wrapped(callback, tile, inputs):
        global _reads
        if not _enabled or not bm_flags._enabled or threading.current_thread() is not threading.main_thread():
            return original(callback, tile, inputs)
        with bm_warm0.controlled(True):
            _reads += 1
            return original(callback, tile, inputs)

    bm_flags.read = wrapped
    _installed = True
