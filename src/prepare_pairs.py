"""Prepare a small, attributed LibriSpeech + synthetic-noise paired demo set."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import json

import numpy as np
import requests
import soundfile as sf

PARQUET_URL = "https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_demo/resolve/main/clean/validation-00000-of-00001.parquet?download=true"


def mix_with_gaussian_noise(clean: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """Create a deterministic noisy counterpart at a requested waveform SNR."""
    signal = np.asarray(clean, dtype=np.float32)
    if signal.ndim != 1 or len(signal) < 256 or not np.isfinite(signal).all():
        raise ValueError("clean must be a finite mono waveform with at least 256 samples")
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite")
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=len(signal)).astype(np.float32)
    clean_rms = float(np.sqrt(np.mean(signal ** 2)))
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    if clean_rms <= 1e-8:
        raise ValueError("clean waveform has no measurable signal energy")
    noise *= clean_rms / (10 ** (snr_db / 20) * noise_rms)
    mixed = signal + noise
    peak = max(float(np.max(np.abs(mixed))), 1e-8)
    peak_scale = min(1.0, 0.98 / peak)
    return (mixed * peak_scale).astype(np.float32)


def prepare_librispeech_pairs(output_dir: str | Path, max_clips: int = 24,
                              sample_rate: int = 16000, seed: int = 42) -> dict:
    """Download the compact LibriSpeech demo and write aligned WAV pairs.

    The source is a small mirror derived from LibriSpeech / OpenSLR SLR12;
    attribution and its CC BY 4.0 source information are documented in
    ``data/DATASET-SOURCE.md``. Only selected clips are materialized, and noisy
    counterparts are generated reproducibly rather than sourced separately.
    """
    if max_clips < 4:
        raise ValueError("max_clips must be at least four for a train/validation split")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install pyarrow to read the compact LibriSpeech demo table") from exc
    response = requests.get(PARQUET_URL, timeout=120)
    response.raise_for_status()
    records = pq.read_table(BytesIO(response.content)).to_pylist()
    if not records:
        raise ValueError("The downloaded LibriSpeech demo table contains no rows")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))[:min(max_clips, len(records))]
    root = Path(output_dir)
    clean_dir, noisy_dir = root / "clean", root / "noisy"
    clean_dir.mkdir(parents=True, exist_ok=True); noisy_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index in order:
        row = records[int(index)]
        audio, source_rate = sf.read(BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if source_rate != sample_rate:
            from math import gcd
            from scipy.signal import resample_poly
            divisor = gcd(int(source_rate), int(sample_rate))
            audio = resample_poly(audio, sample_rate // divisor, source_rate // divisor).astype(np.float32)
        peak = max(float(np.max(np.abs(audio))), 1e-8)
        audio = (audio / peak * .75).astype(np.float32)
        snr = float(rng.choice([5, 10, 15, 20]))
        noisy = mix_with_gaussian_noise(audio, snr, seed + int(index) + 1)
        stem = str(row["id"])
        sf.write(clean_dir / f"{stem}.wav", audio, sample_rate, subtype="PCM_16")
        sf.write(noisy_dir / f"{stem}.wav", noisy, sample_rate, subtype="PCM_16")
        manifest.append({"id": stem, "sample_rate": sample_rate,
                         "duration_seconds": len(audio) / sample_rate,
                         "synthetic_noise_snr_db": snr,
                         "source_dataset": "LibriSpeech / OpenSLR SLR12"})
    result = {"source": PARQUET_URL, "source_license": "CC BY 4.0; attribution required",
              "seed": seed, "pairs": len(manifest), "files": manifest}
    root.joinpath("manifest.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/pairs")
    parser.add_argument("--max-clips", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare_librispeech_pairs(args.output, args.max_clips, seed=args.seed), indent=2))
