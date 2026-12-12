"""Create a synthetic non-speech tone fixture and evaluate a classic denoising baseline."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram
import soundfile as sf

from src.audio_enhancement import make_tone_fixture, spectral_gate, si_sdr


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / "data"; data.mkdir(exist_ok=True)
    (root / "results").mkdir(exist_ok=True)
    clean, noisy, sr = make_tone_fixture(duration=2.5, sample_rate=16000, seed=42)
    enhanced = spectral_gate(noisy, sr, noise_seconds=0.20, strength=1.35)
    # These are signal-analysis measurements on a generated harmonic test tone, not speech scores.
    input_sdr, output_sdr = si_sdr(clean, noisy), si_sdr(clean, enhanced)
    wavfile.write(data / "synthetic-tone-noisy.wav", sr, np.clip(noisy, -1, 1))
    wavfile.write(root / "results" / "synthetic-tone-enhanced.wav", sr, np.clip(enhanced, -1, 1))
    summary = {"fixture": "generated harmonic test tone; not human speech",
               "sample_rate_hz": sr, "duration_seconds": len(clean) / sr,
               "input_si_sdr_db": input_sdr, "spectral_gate_si_sdr_db": output_sdr,
               "enhancement": "classic STFT spectral gate baseline; no trained model or speech benchmark"}
    (root / "results" / "tone-fixture-metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    plots = root / "assets" / "plots"; plots.mkdir(parents=True, exist_ok=True)
    seconds = np.arange(len(clean)) / sr
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(seconds, noisy, color="#bb766e", lw=.55); axes[0].set_title("Noisy synthetic tone · input")
    axes[1].plot(seconds, enhanced, color="#60c6b5", lw=.55); axes[1].set_title("Spectral-gate baseline · output")
    axes[1].set_xlabel("Time (s)")
    for ax in axes: ax.set_ylabel("Amplitude"); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(plots / "tone-fixture-waveform.png", dpi=170, facecolor="#171d24"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, signal, title in zip(axes, [noisy, enhanced], ["Noisy fixture", "Spectral-gate output"]):
        f, t, power = spectrogram(signal, sr, nperseg=512, noverlap=384)
        ax.pcolormesh(t, f, 10 * np.log10(power + 1e-10), shading="auto", cmap="magma", vmin=-100, vmax=-35)
        ax.set(ylim=(0, 3000), title=title, xlabel="Time (s)", ylabel="Frequency (Hz)")
    fig.tight_layout(); fig.savefig(plots / "tone-fixture-spectrogram.png", dpi=170, facecolor="#171d24"); plt.close(fig)
    # A genuine, attributed LibriSpeech utterance is mixed with reproducible
    # stationary noise. The enhancement shown here remains a DSP baseline.
    clean_speech, speech_sr = sf.read(data / "librispeech-clean-sample.wav", dtype="float32")
    if clean_speech.ndim == 2:
        clean_speech = clean_speech.mean(axis=1)
    rng = np.random.default_rng(2026)
    noisy_speech = clean_speech + rng.normal(0, .045, len(clean_speech)).astype(np.float32)
    enhanced_speech = spectral_gate(noisy_speech, speech_sr, noise_seconds=.25, strength=1.3)
    sf.write(data / "librispeech-noisy-sample.wav", noisy_speech, speech_sr, subtype="PCM_16")
    sf.write(data / "librispeech-spectral-gate-sample.wav", enhanced_speech, speech_sr, subtype="PCM_16")
    speech_metrics = {"source": "LibriSpeech / OpenSLR SLR12, CC BY 4.0",
        "recording_id": "1272-128104-0000", "noise": "seeded additive stationary Gaussian noise",
        "enhancer": "classic STFT spectral gate; no trained neural weights",
        "sample_rate_hz": int(speech_sr), "duration_seconds": len(clean_speech) / speech_sr,
        "input_si_sdr_db": si_sdr(clean_speech, noisy_speech),
        "output_si_sdr_db": si_sdr(clean_speech, enhanced_speech),
        "si_sdr_change_db": si_sdr(clean_speech, enhanced_speech) - si_sdr(clean_speech, noisy_speech),
        "speech_quality_metrics": "PESQ/STOI not run; SI-SDR is not a perceptual listening score"}
    (root / "results" / "speech-demo-metrics.json").write_text(json.dumps(speech_metrics, indent=2), encoding="utf8")
    seconds = np.arange(len(clean_speech)) / speech_sr
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for ax, signal, title, color in zip(axes, [clean_speech, noisy_speech, enhanced_speech],
        ["Reference speech · LibriSpeech", "Same speech + generated stationary noise", "STFT spectral-gate output"],
        ["#d9c7a2", "#cf806d", "#60c6b5"]):
        ax.plot(seconds, signal, color=color, lw=.45); ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel("Amplitude"); ax.grid(alpha=.14)
    axes[-1].set_xlabel("Time (s)"); fig.tight_layout()
    fig.savefig(plots / "audio-waveform-comparison.png", dpi=170, facecolor="#171d24"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, signal, title in zip(axes, [noisy_speech, enhanced_speech],
                                 ["Speech + generated noise", "Spectral-gate output"]):
        f, t, power = spectrogram(signal, speech_sr, nperseg=512, noverlap=384)
        ax.pcolormesh(t, f, 10 * np.log10(power + 1e-10), shading="auto", cmap="magma", vmin=-100, vmax=-35)
        ax.set(ylim=(0, 5000), title=title, xlabel="Time (s)", ylabel="Frequency (Hz)")
    fig.tight_layout(); fig.savefig(plots / "audio-spectrogram-comparison.png", dpi=170, facecolor="#171d24"); plt.close(fig)
    print(json.dumps(speech_metrics, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
