"""Interactive Gradio audio upload/inference app using CrispAI's real enhancers."""
from __future__ import annotations

from pathlib import Path
import tempfile

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from src.audio_enhancement import (enhance_with_masknet, load_audio, load_masknet_checkpoint,
    si_sdr, spectral_gate)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "results" / "masknet.pt"
SAMPLE_NOISY = ROOT / "data" / "librispeech-noisy-sample.wav"
SAMPLE_CLEAN = ROOT / "data" / "librispeech-clean-sample.wav"


def enhance_upload(audio_path: str | None, clean_reference_path: str | None,
                   method: str, gate_strength: float, checkpoint_path: str | None = None):
    if not audio_path:
        return None, None, {"error": "Upload or select an audio file."}
    audio, sample_rate = load_audio(audio_path, sample_rate=16000)
    if "MaskNet" in method:
        checkpoint = Path(checkpoint_path) if checkpoint_path else CHECKPOINT
        if not checkpoint.is_file():
            return None, None, {"error": "The reduced demo checkpoint is missing. Run the paired training command first."}
        model = load_masknet_checkpoint(checkpoint)
        enhanced = enhance_with_masknet(audio, sample_rate, model)
        method_name = "CrispAI MaskNet · small single-speaker demo checkpoint"
    else:
        enhanced = spectral_gate(audio, sample_rate, strength=float(gate_strength))
        method_name = "STFT spectral-gate baseline"
    out = tempfile.NamedTemporaryFile(prefix="crispaI-enhanced-", suffix=".wav", delete=False)
    out.close(); sf.write(out.name, enhanced, sample_rate, subtype="PCM_16")
    metrics = {"method": method_name, "sample_rate_hz": sample_rate,
               "duration_seconds": len(enhanced) / sample_rate,
               "warning": "SI-SDR is only computed when a clean aligned reference is supplied; it is not a listening score."}
    if clean_reference_path:
        reference, ref_rate = load_audio(clean_reference_path, sample_rate=sample_rate)
        length = min(len(reference), len(audio), len(enhanced))
        metrics["reference_si_sdr_input_db"] = si_sdr(reference[:length], audio[:length])
        metrics["reference_si_sdr_output_db"] = si_sdr(reference[:length], enhanced[:length])
        metrics["reference_si_sdr_change_db"] = metrics["reference_si_sdr_output_db"] - metrics["reference_si_sdr_input_db"]
        metrics["reference_duration_match"] = len(reference) == len(audio)
    else:
        metrics["reference_si_sdr_input_db"] = None
        metrics["reference_si_sdr_output_db"] = None
    times = np.arange(len(audio)) / sample_rate
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(times, audio, color="#cf806d", lw=.45, label="input")
    ax.plot(times[:len(enhanced)], enhanced, color="#60c6b5", lw=.45, label="enhanced")
    ax.set(xlabel="Time (s)", ylabel="Amplitude", title="Uploaded audio · before / after")
    ax.grid(alpha=.15); ax.legend(frameon=False); fig.tight_layout()
    return out.name, fig, metrics


def build_demo(checkpoint_path: str | Path | None = None):
    active_checkpoint = Path(checkpoint_path) if checkpoint_path else CHECKPOINT
    with gr.Blocks(title="CrispAI · Speech enhancement") as demo:
        gr.Markdown("# CrispAI\nUpload audio and compare a transparent STFT baseline with the small paired-data MaskNet checkpoint. Add a clean aligned reference to compute SI-SDR. The checkpoint is a narrow single-speaker demo, not a DNS-trained model.")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(label="Noisy input", type="filepath", value=str(SAMPLE_NOISY))
                reference = gr.Audio(label="Optional aligned clean reference", type="filepath", value=str(SAMPLE_CLEAN))
                options = ["CrispAI MaskNet · paired-data demo", "STFT spectral-gate baseline"]
                default_method = options[0] if active_checkpoint.exists() else options[1]
                method = gr.Radio(options, value=default_method, label="Enhancement method")
                strength = gr.Slider(.5, 3, value=1.3, step=.1, label="Spectral gate strength (baseline only)")
                run = gr.Button("Enhance uploaded audio", variant="primary")
            with gr.Column():
                output_audio = gr.Audio(label="Enhanced audio", type="filepath", interactive=False)
                waveform = gr.Plot(label="Waveform comparison")
                metrics = gr.JSON(label="Metrics and method notes")
        run.click(lambda audio_path, reference_path, selected_method, gate: enhance_upload(
            audio_path, reference_path, selected_method, gate, str(active_checkpoint)),
            [audio, reference, method, strength], [output_audio, waveform, metrics])
        gr.Markdown("Speech sample attribution, data source licenses, training instructions, and limitations are documented in `data/DATASET-SOURCE.md`.")
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860, share=False)
