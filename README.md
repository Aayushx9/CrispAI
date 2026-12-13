![CrispAI — audio engineering, signal analysis, and careful listening](assets/readme/crispai-banner.svg)

# CrispAI · Speech Enhancement Research

> **Current public site** (the redesign shown below is local and not deployed): [aayushx9.github.io/CrispAI](https://aayushx9.github.io/CrispAI/) · **Repository:** [Aayushx9/CrispAI](https://github.com/Aayushx9/CrispAI)

CrispAI compares an STFT spectral-gate baseline with a compact paired-data MaskNet experiment. The rebuilt listening lab plays genuine saved WAV outputs, reports the matching measured SI-SDR values, and inspects a user-selected audio file locally in the browser without uploading or enhancing it.

![CrispAI listening lab comparing actual held-out audio and SI-SDR metrics](assets/readme/crispai-interactive-demo.png)

[View the full-page website capture, including local waveform inspection](assets/readme/crispai-website-final.png)

## Signal path

![CrispAI workflow: waveform, STFT, spectral gate or MaskNet, ISTFT, and listening/evaluation](assets/readme/crispai-workflow.svg)

- Load mono audio and resample to 16 kHz.
- Compare the classic STFT gate with the small convolutional magnitude-mask network.
- Reconstruct the waveform and inspect saved before/after files.
- Use SI-SDR only when a clean aligned reference is available; listen to the result as well.

## Technology stack

Python, NumPy, SciPy, librosa, SoundFile, PyTorch, Matplotlib, and Gradio for audio processing/training; the Pages lab uses HTML audio controls, CSS, and browser Web Audio APIs for local file inspection.

## Measured outputs

On the six-second constructed LibriSpeech/noise mixture, SI-SDR changes **7.67 → 13.16 dB** after the spectral gate (**+5.49 dB**). The reduced MaskNet run uses 19 train and five held-out clips from one speaker; mean validation SI-SDR changes **12.447 → 12.584 dB** over two epochs. Neither metric is a perceptual-quality score or broad generalization result.

![Actual saved MaskNet held-out waveform and spectrogram comparison](assets/plots/audio-masknet-validation.png)

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # reproduce baseline outputs and plots
python -m src.app                  # local audio enhancement UI at http://127.0.0.1:7860
python -m pytest -q
python -m http.server 8000 --directory docs   # static listening lab at localhost:8000
```

The Pages site can analyze a selected browser-supported audio file under 50 MB for duration, sample rate, channels, RMS, peak, and waveform locally. Its enhancement players use precomputed Python outputs; uploaded audio is not denoised on Pages.

## Notebook, attribution, and limits

- [Project walkthrough and training path](notebooks/demo.ipynb) · [Open in Colab](https://colab.research.google.com/github/Aayushx9/CrispAI/blob/main/notebooks/demo.ipynb)
- The expanded local notebook is [`notebooks/FULL_NOTEBOOK_CrispAI.ipynb`](notebooks/FULL_NOTEBOOK_CrispAI.ipynb); it is not yet present in the public repository tree.
- The speech sample is LibriSpeech / OpenSLR SLR12, **CC BY 4.0**. See [`data/DATASET-SOURCE.md`](data/DATASET-SOURCE.md) for full attribution and data preparation.

The MaskNet run uses 24 utterances from one speaker with generated noise—not DNS-scale training. PESQ/STOI were not run. Noise reduction can remove desired speech; SI-SDR does not prove intelligibility. **Author:** Aayush Bharadwaj. No project license is selected.
