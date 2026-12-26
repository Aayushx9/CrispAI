"""Intrusive metrics. All need a clean reference of the same recording."""
import numpy as np
from ..processing.audio import resample

def si_sdr(ref, est):
    ref, est = ref - ref.mean(), est - est.mean()
    target = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12) * ref
    return float(10 * np.log10((np.sum(target ** 2) + 1e-12) / (np.sum((est - target) ** 2) + 1e-12)))

def score(ref, est, sr):
    n = min(len(ref), len(est))
    a, b = resample(ref[:n], sr, 16000), resample(est[:n], sr, 16000)
    out = {"si_sdr": si_sdr(a, b)}
    for name in ("stoi", "pesq"):
        try:
            if name == "stoi":
                from pystoi import stoi
                out[name] = float(stoi(a, b, 16000))
            else:
                from pesq import pesq
                out[name] = float(pesq(16000, a, b, "wb"))
        except Exception:      # optional package missing, or clip unsuitable
            out[name] = None
    return out

def mix(clean, noise, snr_db):
    """Add noise to clean speech at a chosen signal-to-noise ratio."""
    noise = np.resize(noise, len(clean))
    gain = np.sqrt(np.mean(clean ** 2) / (np.mean(noise ** 2) * 10 ** (snr_db / 10) + 1e-12))
    y = clean + gain * noise
    scale = min(1.0, 0.99 / (np.abs(y).max() + 1e-12))
    return (y * scale).astype(np.float32), (clean * scale).astype(np.float32)
