"""CrispAI Gradio app. Run: python app.py"""
from pathlib import Path
import gradio as gr
from src.core.pipeline import enhance, figure
from src.models.enhancers import METHODS
import matplotlib.pyplot as plt

SAMPLES = Path(__file__).parent / "data/samples"

def make_demo(noise="Babble", snr=5):
    """Mix a bundled speech clip with bundled noise, so there is always something to try."""
    import tempfile
    import soundfile as sf
    from src.evaluation.metrics import mix
    from src.processing.audio import load
    speech, sr, _ = load(sorted((SAMPLES / "clean").glob("*.wav"))[0])
    noisy, clean = mix(speech, load(SAMPLES / f"noise/{noise}_1.wav")[0], float(snr))
    paths = [tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name for _ in range(2)]
    for p, y in zip(paths, (noisy, clean)):
        sf.write(p, y, sr)
    return paths

def process(audio, method, strength, reference):
    if not audio:
        raise gr.Error("Upload, record or create a demo recording first.")
    try:
        r = enhance(audio, method, float(strength), reference)
    except ValueError as e:
        raise gr.Error(str(e))
    s = r["stats"]
    text = (f"**{s['duration_s']:.1f} s at {s['sample_rate']} Hz**, processed in {s['processing_s']:.2f} s "
            f"({s['times_real_time']:.0f}x real time). Level change {s['level_change_db']:+.1f} dB.")
    if r["notes"]:
        text += "\n\n" + " ".join(r["notes"])
    if r["metrics"]:
        rows = "".join(f"\n| {label} | {fmt(r['metrics']['noisy'][k])} | {fmt(r['metrics']['enhanced'][k])} |"
                       for k, label in [("si_sdr", "SI-SDR (dB)"), ("stoi", "STOI"), ("pesq", "PESQ (wideband)")])
        text += "\n\n| Against the clean reference | Original | Enhanced |\n|---|---|---|" + rows
    else:
        text += "\n\nQuality scores need a clean reference of the same recording, so none are shown."
    fig = figure(r["input"], r["output"], r["sr"]); plt.close(fig)
    return r["path"], fig, text

def fmt(v):
    return "unavailable" if v is None else f"{v:.3f}"

def build():
    with gr.Blocks(title="CrispAI") as demo:
        gr.Markdown("# CrispAI\nReduce background noise in speech, then compare the two by ear and by eye. Runs on your CPU.")
        with gr.Row():
            with gr.Column(min_width=280):
                audio = gr.Audio(label="Noisy recording", type="filepath", sources=["upload", "microphone"])
                method = gr.Radio(list(METHODS), value=list(METHODS)[0], label="Method")
                strength = gr.Slider(0, 1, 1, step=0.05, label="Strength")
                run = gr.Button("Enhance", variant="primary")
                with gr.Accordion("No file? Create a demo mix", open=True):
                    noise = gr.Dropdown(["AirConditioner", "Babble", "CopyMachine", "Munching"], value="Babble", label="Noise")
                    snr = gr.Slider(-5, 20, 5, step=1, label="Speech-to-noise ratio (dB)")
                    demo_button = gr.Button("Create demo mix")
                with gr.Accordion("Clean reference (optional, enables scores)", open=False):
                    reference = gr.Audio(label="Clean reference", type="filepath", sources=["upload"])
            with gr.Column(scale=2):
                output = gr.Audio(label="Enhanced (play and download)", type="filepath")
                text = gr.Markdown("Results will appear here after you enhance a recording.")
                plot = gr.Plot(label="Waveform and spectrogram")
        demo_button.click(make_demo, [noise, snr], [audio, reference])
        run.click(process, [audio, method, strength, reference], [output, plot, text])
    return demo

if __name__ == "__main__":
    build().queue().launch(max_file_size="30mb")
