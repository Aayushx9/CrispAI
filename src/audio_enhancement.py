"""Audio enhancement experiments with a CPU spectral baseline and PyTorch mask net.

Bundled audio demonstrations use generated test tones, not speech.  They verify
signal loading, enhancement, visualization and metric plumbing only; speech
quality claims require licensed paired speech data and human listening.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import istft, stft


def load_audio(path: str | Path, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Load mono audio with librosa when present, otherwise use soundfile + scipy."""
    try:
        import librosa
        audio, sr = librosa.load(str(path), sr=sample_rate, mono=True)
        return audio.astype(np.float32), int(sr)
    except ImportError:
        try:
            import soundfile as sf
            from scipy.signal import resample_poly
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install librosa or soundfile to load audio files") from exc
        audio, sr = sf.read(path, always_2d=True)
        mono = audio.mean(axis=1)
        if sr != sample_rate:
            from math import gcd
            common = gcd(int(sr), int(sample_rate))
            mono = resample_poly(mono, sample_rate // common, sr // common)
        return mono.astype(np.float32), sample_rate


def spectral_gate(noisy: np.ndarray, sample_rate: int, noise_seconds: float = 0.25,
                 strength: float = 1.5) -> np.ndarray:
    """Simple STFT noise gate; baseline, not the learned enhancement model."""
    signal = np.asarray(noisy, dtype=np.float32)
    if signal.ndim != 1 or len(signal) < 256:
        raise ValueError("Expected a mono waveform with at least 256 samples")
    if sample_rate <= 0 or noise_seconds <= 0 or strength < 0:
        raise ValueError("sample_rate/noise_seconds must be positive and strength non-negative")
    nperseg = min(512, max(128, 2 ** int(np.floor(np.log2(min(len(signal), 512))))))
    noverlap = nperseg // 2
    _, _, spectrum = stft(signal, fs=sample_rate, nperseg=nperseg, noverlap=noverlap,
                          boundary="zeros", padded=True)
    magnitude = np.abs(spectrum)
    noise_frames = max(1, int(noise_seconds * sample_rate / (nperseg - noverlap)))
    noise_profile = np.median(magnitude[:, :noise_frames], axis=1, keepdims=True)
    mask = np.clip((magnitude - strength * noise_profile) / (magnitude + 1e-8), 0.05, 1.0)
    _, enhanced = istft(spectrum * mask, fs=sample_rate, nperseg=nperseg, noverlap=noverlap,
                        input_onesided=True, boundary=True)
    return enhanced[:len(signal)].astype(np.float32)


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Scale-invariant signal-to-distortion ratio in dB."""
    ref = np.asarray(reference, dtype=float)
    est = np.asarray(estimate, dtype=float)
    if ref.shape != est.shape or ref.ndim != 1:
        raise ValueError("reference and estimate must be same-length mono arrays")
    ref = ref - ref.mean(); est = est - est.mean()
    projection = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12) * ref
    noise = est - projection
    return float(10 * np.log10((np.dot(projection, projection) + 1e-12) /
                               (np.dot(noise, noise) + 1e-12)))


def make_tone_fixture(duration: float = 2.0, sample_rate: int = 16000,
                      seed: int = 42) -> tuple[np.ndarray, np.ndarray, int]:
    """Create a deterministic harmonic test signal and white noise (not human speech)."""
    if duration <= 0 or sample_rate < 4000:
        raise ValueError("duration must be positive and sample_rate at least 4000 Hz")
    rng = np.random.default_rng(seed)
    time = np.arange(int(duration * sample_rate)) / sample_rate
    clean = (0.34 * np.sin(2 * np.pi * 190 * time) + 0.20 * np.sin(2 * np.pi * 380 * time)
             + 0.10 * np.sin(2 * np.pi * 570 * time))
    clean *= (0.72 + 0.28 * np.sin(2 * np.pi * 1.3 * time) ** 2)
    clean[time < min(0.25, duration / 5)] = 0.0  # Noise-only pre-roll for profile estimation.
    noisy = clean + rng.normal(0, 0.16, size=len(time))
    return clean.astype(np.float32), noisy.astype(np.float32), sample_rate


def render_validation_plot(audio_dir: str | Path, output_path: str | Path) -> Path:
    """Render waveform/spectrogram views of one paired MaskNet holdout sample."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    from scipy.signal import spectrogram
    source = Path(audio_dir)
    tracks = [sf.read(source / f"{name}.wav", dtype="float32") for name in ("clean", "noisy", "enhanced")]
    sample_rates = {int(sr) for _, sr in tracks}
    if len(sample_rates) != 1 or len({len(wave) for wave, _ in tracks}) != 1:
        raise ValueError("Validation audio files must share sample rate and duration")
    sr = sample_rates.pop()
    time = np.arange(len(tracks[0][0])) / sr
    output = Path(output_path); output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    for (wave, _), label, color in zip(tracks,
        ["Clean reference · held-out", "Noisy input · seeded mixture", "MaskNet output · held-out"],
        ["#d9c7a2", "#cf806d", "#60c6b5"]):
        axes[0].plot(time, wave, color=color, lw=.45, label=label, alpha=.9)
    axes[0].set(ylabel="Amplitude", xlabel="Time (s)", title="Waveform · same utterance")
    axes[0].legend(frameon=False, fontsize=7); axes[0].grid(alpha=.14)
    for axis, (wave, _), title in zip(axes[1:], [tracks[1], tracks[2]],
                                     ["Noisy input", "MaskNet output"]):
        freq, time_bins, power = spectrogram(wave, sr, nperseg=512, noverlap=384)
        axis.pcolormesh(time_bins, freq, 10 * np.log10(power + 1e-10),
                        shading="auto", cmap="magma", vmin=-100, vmax=-35)
        axis.set(ylim=(0, 5000), xlabel="Time (s)", ylabel="Hz", title=title)
    fig.tight_layout(); fig.savefig(output, dpi=170, facecolor="#171d24"); plt.close(fig)
    return output


try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


if nn is not None:
    class MaskNet(nn.Module):
        """Compact magnitude-spectrogram mask estimator for supervised paired training."""
        def __init__(self, channels: int = 16):
            super().__init__()
            self.network = nn.Sequential(
                nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(),
                nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                nn.Conv2d(channels, 1, 1), nn.Sigmoid())

        def forward(self, magnitude):
            return self.network(magnitude)

    def train_masknet(noisy_specs, clean_specs, epochs: int = 3, lr: float = 1e-3,
                      device: str | None = None):
        """Train an ideal-ratio-mask estimator on paired, aligned spectrograms."""
        if noisy_specs.shape != clean_specs.shape or noisy_specs.ndim != 4:
            raise ValueError("spectrogram arrays must have equal [batch, 1, freq, time] shapes")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = MaskNet().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        x = torch.as_tensor(noisy_specs, dtype=torch.float32, device=device)
        y = torch.as_tensor(clean_specs, dtype=torch.float32, device=device)
        target = torch.clamp(y / (x + 1e-8), 0, 1)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(x) - target) ** 2)
            loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        return model.to("cpu"), losses

    def load_masknet_checkpoint(path: str | Path):
        """Load a project MaskNet state dictionary for CPU inference."""
        model = MaskNet()
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # older supported PyTorch releases
            state = torch.load(path, map_location="cpu")
        model.load_state_dict(state)
        return model.eval()

    def predict_mask(model, magnitude: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            x = torch.as_tensor(magnitude[None, None], dtype=torch.float32)
            return model(x)[0, 0].cpu().numpy()

    def enhance_with_masknet(noisy: np.ndarray, sample_rate: int, model) -> np.ndarray:
        """Apply a trained MaskNet to a mono waveform using an STFT magnitude mask."""
        signal = np.asarray(noisy, dtype=np.float32)
        if signal.ndim != 1 or len(signal) < 256 or sample_rate <= 0:
            raise ValueError("Expected a valid mono waveform and positive sample rate")
        _, _, spectrum = stft(signal, fs=sample_rate, nperseg=512, noverlap=256,
                              boundary="zeros", padded=True)
        magnitude = np.abs(spectrum)
        scale = max(float(magnitude.max()), 1e-8)
        mask = predict_mask(model, magnitude / scale)
        _, enhanced = istft(spectrum * mask, fs=sample_rate, nperseg=512, noverlap=256,
                            input_onesided=True, boundary=True)
        return enhanced[:len(signal)].astype(np.float32)

    def optional_speech_metrics(reference: np.ndarray, estimate: np.ndarray, sample_rate: int) -> dict:
        """Run PESQ/STOI only when their optional packages are installed."""
        if np.asarray(reference).shape != np.asarray(estimate).shape:
            raise ValueError("reference and estimate must have equal shapes")
        output = {}
        try:
            from pesq import pesq
            output["pesq_wb"] = float(pesq(sample_rate, reference, estimate, "wb"))
        except ImportError:
            output["pesq_wb"] = None
        try:
            from pystoi import stoi
            output["stoi"] = float(stoi(reference, estimate, sample_rate, extended=False))
        except ImportError:
            output["stoi"] = None
        output["note"] = "PESQ/STOI are optional and were not run here; interpret them only with suitable speech references and test conditions."
        return output

    def train_from_pairs(pair_dir: str | Path, output_path: str | Path,
                         sample_rate: int = 16000, epochs: int = 5, seed: int = 42,
                         device: str | None = None) -> dict:
        """Train/evaluate a compact MaskNet from aligned `clean/` and `noisy/` WAV pairs.

        Matching file stems are required. A clip-level split is used so windows
        from the same recording cannot appear in both the train and validation sets.
        """
        import json
        import soundfile as sf
        from sklearn.model_selection import train_test_split
        root = Path(pair_dir)
        clean_files = {p.stem: p for p in (root / "clean").glob("*.wav")}
        noisy_files = {p.stem: p for p in (root / "noisy").glob("*.wav")}
        stems = sorted(clean_files.keys() & noisy_files.keys())
        if len(stems) < 2:
            raise ValueError("Provide at least two matched WAV pairs under clean/ and noisy/")
        train_ids, validation_ids = train_test_split(stems, test_size=0.2, random_state=seed)
        torch.manual_seed(seed)

        def load_pair(stem):
            clean, sr_clean = load_audio(clean_files[stem], sample_rate)
            noisy, sr_noisy = load_audio(noisy_files[stem], sample_rate)
            if sr_clean != sr_noisy:
                raise ValueError(f"Sample-rate mismatch for pair {stem}")
            # Five-second clips keep the paired training path practical on CPU.
            length = min(len(clean), len(noisy), sample_rate * 5)
            clean, noisy = clean[:length], noisy[:length]
            _, _, clean_spec = stft(clean, fs=sample_rate, nperseg=512, noverlap=256,
                                    boundary="zeros", padded=True)
            _, _, noisy_spec = stft(noisy, fs=sample_rate, nperseg=512, noverlap=256,
                                    boundary="zeros", padded=True)
            scale = max(float(np.abs(noisy_spec).max()), 1e-8)
            return clean, noisy, np.abs(clean_spec) / scale, np.abs(noisy_spec) / scale

        train_pairs = [load_pair(stem) for stem in train_ids]
        width = max(pair[2].shape[1] for pair in train_pairs)
        def pad(spec, target_width):
            return np.pad(spec[:, :target_width], ((0, 0), (0, max(0, target_width - spec.shape[1]))))
        clean_specs = np.stack([pad(pair[2], width) for pair in train_pairs])[:, None].astype(np.float32)
        noisy_specs = np.stack([pad(pair[3], width) for pair in train_pairs])[:, None].astype(np.float32)
        model, history = train_masknet(noisy_specs, clean_specs, epochs=epochs, device=device)
        validation = []
        validation_audio_dir = Path(output_path).parent / "masknet-validation-audio"
        validation_audio_dir.mkdir(parents=True, exist_ok=True)
        for stem in validation_ids:
            clean, noisy, _, _ = load_pair(stem)
            enhanced = enhance_with_masknet(noisy, sample_rate, model)
            length = min(len(clean), len(enhanced))
            validation.append({"file_id": stem,
                               "si_sdr_input_db": si_sdr(clean[:length], noisy[:length]),
                               "si_sdr_output_db": si_sdr(clean[:length], enhanced[:length])})
            if len(validation) == 1:
                sf.write(validation_audio_dir / "clean.wav", clean[:length], sample_rate, subtype="PCM_16")
                sf.write(validation_audio_dir / "noisy.wav", noisy[:length], sample_rate, subtype="PCM_16")
                sf.write(validation_audio_dir / "enhanced.wav", enhanced[:length], sample_rate, subtype="PCM_16")
        summary = {"paired_files": len(stems), "train_files": len(train_ids),
                   "validation_files": len(validation_ids), "epochs": epochs,
                   "max_seconds_per_pair": 5,
                   "validation_audio_id": validation[0]["file_id"],
                   "training_device": device or ("cuda" if torch.cuda.is_available() else "cpu"),
                   "training_loss": history,
                   "mean_validation_si_sdr_input_db": float(np.mean([x["si_sdr_input_db"] for x in validation])),
                   "mean_validation_si_sdr_output_db": float(np.mean([x["si_sdr_output_db"] for x in validation])),
                   "validation_pairs": validation,
                   "limitations": "SI-SDR is a signal metric; listening and speech-perception metrics are also required."}
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)
        out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        return summary
else:
    class MaskNet:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch to train or run the MaskNet enhancement model")

    def train_masknet(*args, **kwargs):  # pragma: no cover
        raise ImportError("Install torch to train the MaskNet enhancement model")

    def predict_mask(*args, **kwargs):  # pragma: no cover
        raise ImportError("Install torch to run the MaskNet enhancement model")

    def load_masknet_checkpoint(*args, **kwargs):  # pragma: no cover
        raise ImportError("Install torch to load the MaskNet checkpoint")

    def enhance_with_masknet(*args, **kwargs):  # pragma: no cover
        raise ImportError("Install torch to run the MaskNet enhancement model")

    def optional_speech_metrics(*args, **kwargs):  # pragma: no cover
        raise ImportError("Install torch to evaluate enhanced audio")
