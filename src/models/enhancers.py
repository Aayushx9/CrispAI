"""Two enhancers: a transparent DSP baseline and the pretrained RNNoise network."""
import ctypes
import platform
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import stft, istft, correlate
from ..processing.audio import resample

def spectral_gate(x, sr, strength=1.0):
    """Wiener-style gain from a noise floor estimated as a low percentile in each frequency bin."""
    n = min(512 if sr <= 16000 else 1024, len(x))
    _, _, X = stft(x, sr, nperseg=n, noverlap=3 * n // 4)
    power = np.abs(X) ** 2
    noise = np.percentile(power, 15, axis=1, keepdims=True) * 2.0
    snr = uniform_filter(power, size=(3, 5)) / (noise + 1e-12)
    gain = np.clip(1 - strength / (snr + 1e-12), 0.08, 1.0)
    _, y = istft(X * gain, sr, nperseg=n, noverlap=3 * n // 4)
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)].astype(np.float32)

@lru_cache(maxsize=1)
def _library():
    """Load the RNNoise C library shipped inside the pyrnnoise wheel.

    The Python wrapper is not imported: older releases (the only ones with wheels for
    macOS 14 and 15) fail against current versions of its audiolab dependency.
    """
    spec = find_spec("pyrnnoise")
    name = {"Darwin": "librnnoise.dylib", "Windows": "rnnoise.dll"}.get(platform.system(), "librnnoise.so")
    path = Path(spec.submodule_search_locations[0]) / name if spec else None
    if path is None or not path.is_file():
        raise ValueError("RNNoise is not installed. Run: pip install -r requirements.txt "
                         "(see README for supported platforms). The spectral gate still works.")
    lib = ctypes.CDLL(str(path))
    pointer = ctypes.POINTER(ctypes.c_float)
    lib.rnnoise_create.argtypes, lib.rnnoise_create.restype = [ctypes.c_void_p], ctypes.c_void_p
    lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
    lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, pointer, pointer]
    lib.rnnoise_process_frame.restype = ctypes.c_float
    return lib

def _denoise(pcm):
    """Run 10 ms frames through one recurrent state. Samples are float32 in int16 range."""
    lib, size, pointer = _library(), 480, ctypes.POINTER(ctypes.c_float)
    frames = np.pad(pcm, (0, -len(pcm) % size)).astype(np.float32).reshape(-1, size)
    out = np.zeros_like(frames)
    state = lib.rnnoise_create(None)
    try:
        for i, frame in enumerate(frames):
            frame = np.ascontiguousarray(frame)
            lib.rnnoise_process_frame(state, out[i].ctypes.data_as(pointer), frame.ctypes.data_as(pointer))
    finally:
        lib.rnnoise_destroy(state)
    return np.clip(out.ravel(), -32768, 32767).astype(np.int16)

def rnnoise(x, sr, strength=1.0):
    """Xiph RNNoise (weights bundled in pyrnnoise). Runs at 48 kHz mono."""
    up = resample(x, sr, 48000)
    pcm = (np.clip(np.concatenate([up, np.zeros(4800)]), -1, 1) * 32767).astype(np.int16)
    out = _denoise(pcm).astype(np.float32) / 32767
    # Remove the model's processing delay so before/after stay time aligned.
    lags = correlate(out[: len(up) + 2400], up, mode="valid", method="fft")
    out = out[int(np.argmax(lags)):][: len(up)]
    out = np.pad(out, (0, len(up) - len(out)))
    y = resample(out, 48000, sr)[: len(x)]
    y = np.pad(y, (0, len(x) - len(y)))
    return (strength * y + (1 - strength) * x).astype(np.float32)

METHODS = {"RNNoise (neural)": rnnoise, "Spectral gate (DSP baseline)": spectral_gate}
