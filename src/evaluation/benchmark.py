"""96 mixtures: 8 clean clips x 4 noises x 3 SNRs. Run: python -m src.evaluation.benchmark"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from .metrics import mix, score
from ..core.pipeline import figure
from ..models.enhancers import METHODS
from ..processing.audio import load

def main(root="."):
    root, rows = Path(root), []
    clean = sorted((root / "data/samples/clean").glob("*.wav"))
    noise = sorted((root / "data/samples/noise").glob("*.wav"))
    for c in clean:
        speech, sr, _ = load(c)
        for n in noise:
            for snr in (0, 5, 10):
                noisy, ref = mix(speech, load(n)[0], snr)
                for name, fn in {"Unprocessed": None, **METHODS}.items():
                    start = time.perf_counter()
                    y = noisy if fn is None else fn(noisy, sr)
                    took = time.perf_counter() - start
                    rows.append(dict(clip=c.stem, noise=n.stem.split("_")[0], snr=snr, method=name,
                                     rtf=0 if fn is None else took / (len(noisy) / sr), **score(ref, y, sr)))
    df = pd.DataFrame(rows)
    (root / "results").mkdir(exist_ok=True)
    df.to_csv(root / "results/benchmark.csv", index=False)
    cols = ["si_sdr", "stoi", "pesq"]
    table = lambda by: df.groupby(by)[cols].mean().round(3).reset_index().to_dict("records")
    summary = dict(mixtures=len(clean) * len(noise) * 3, overall=table("method"), by_snr=table(["snr", "method"]),
                   by_noise=table(["noise", "method"]),
                   rtf=df[df.method != "Unprocessed"].groupby("method").rtf.mean().round(4).to_dict())
    (root / "results/summary.json").write_text(json.dumps(summary, indent=1))
    examples(root, clean, noise, summary)
    return df, summary

def examples(root, clean, noise, summary):
    """Real audio for the showcase: first clean clip with each noise at 5 dB."""
    assets = root / "showcase/assets"
    assets.mkdir(parents=True, exist_ok=True)
    speech, sr, _ = load(clean[0])
    names = []
    for n in noise:
        key = n.stem.split("_")[0]
        noisy, _ = mix(speech, load(n)[0], 5)
        audio = {"noisy": noisy, "rnnoise": METHODS["RNNoise (neural)"](noisy, sr),
                 "gate": METHODS["Spectral gate (DSP baseline)"](noisy, sr)}
        for kind, y in audio.items():
            sf.write(assets / f"{key}-{kind}.wav", np.clip(y, -1, 1), sr, subtype="PCM_16")
        fig = figure(noisy, audio["rnnoise"], sr)
        fig.savefig(assets / f"{key}.png", dpi=110)
        names.append(key)
    (root / "showcase/data.js").write_text("const R=" + json.dumps({**summary, "examples": names}) + ";")

if __name__ == "__main__":
    print(json.dumps(main()[1], indent=1))
