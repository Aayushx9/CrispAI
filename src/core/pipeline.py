"""The one code path used by the app, notebook and benchmark."""
import tempfile
import time
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..processing.audio import load
from ..models.enhancers import METHODS
from ..evaluation.metrics import score

def enhance(path, method="RNNoise (neural)", strength=1.0, reference=None):
    if method not in METHODS:
        raise ValueError("Unknown enhancement method.")
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be between 0 and 1.")
    x, sr, notes = load(path)
    start = time.perf_counter()
    y = np.clip(METHODS[method](x, sr, strength), -1, 1)
    seconds = time.perf_counter() - start
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(out, y, sr)
    stats = {"duration_s": len(x) / sr, "sample_rate": sr, "processing_s": seconds,
             "times_real_time": len(x) / sr / max(seconds, 1e-9),
             "level_change_db": float(10 * np.log10((np.mean(y ** 2) + 1e-12) / (np.mean(x ** 2) + 1e-12)))}
    metrics = None
    if reference:
        ref, ref_sr, _ = load(reference)
        if ref_sr != sr or abs(len(ref) - len(x)) > sr // 10:
            raise ValueError("The clean reference must match the noisy file's sample rate and length.")
        metrics = {"noisy": score(ref, x, sr), "enhanced": score(ref, y, sr)}
    return dict(input=x, output=y, sr=sr, path=out, stats=stats, metrics=metrics, notes=notes)

def figure(x, y, sr):
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    t = np.arange(len(x)) / sr
    for col, (sig, name) in enumerate([(x, "Original"), (y, "Enhanced")]):
        ax[0, col].plot(t, sig, linewidth=.5, color="#b45309" if col == 0 else "#0e7490")
        ax[0, col].set_title(name); ax[0, col].set_ylim(-1.05 * np.abs(x).max(), 1.05 * np.abs(x).max())
        ax[1, col].specgram(sig + 1e-10, NFFT=512, Fs=sr, noverlap=384, cmap="magma", vmin=-120, vmax=-20)
        ax[1, col].set_xlabel("seconds")
    ax[1, 0].set_ylabel("Hz")
    fig.tight_layout()
    return fig
