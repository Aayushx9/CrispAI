"""Safe audio loading and resampling."""
from math import gcd
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MAX_SECONDS, MAX_BYTES = 120, 30 * 1024 * 1024

def resample(x, sr, target):
    if sr == target:
        return x
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)

def load(path):
    """Return (mono float32, sample_rate, notes). Raises ValueError with a readable message."""
    path = Path(path)
    if not path.is_file():
        raise ValueError("No audio file was provided.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("File is larger than 30 MB.")
    try:
        info = sf.info(str(path))
        if info.duration > MAX_SECONDS:
            raise ValueError(f"Recording is longer than {MAX_SECONDS} seconds. Please trim it.")
        if not 8000 <= info.samplerate <= 192000:
            raise ValueError("Sample rate must be between 8 and 192 kHz.")
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError):
        raise ValueError("Could not read this file. Use WAV, FLAC, OGG or MP3.")
    notes = []
    if x.shape[1] > 1:
        notes.append(f"{x.shape[1]} channels were mixed to mono.")
    x = x.mean(axis=1)
    if len(x) < sr // 10:
        raise ValueError("Recording is shorter than 0.1 seconds.")
    if not np.isfinite(x).all():
        raise ValueError("The file contains invalid sample values.")
    return x, sr, notes
