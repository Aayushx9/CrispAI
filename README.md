# CrispAI · Speech enhancement research prototype

This project includes audio loading/resampling, waveform and spectrogram analysis, a transparent STFT spectral-gate baseline, SI-SDR evaluation, and a compact PyTorch spectrogram-mask network with a paired-WAV training/evaluation command. The included spoken sample is LibriSpeech under CC BY 4.0; reproducible noisy and enhanced files are derived from it with seeded additive noise.

**Project site:** `docs/index.html` (not published) · **Repository:** not created · **Colab:** notebook is ready after a repository URL is added once one exists.

![Attributed speech waveform comparison](assets/plots/audio-waveform-comparison.png)

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m pytest -q
```

The six-second speech fixture's SI-SDR changed from **7.67 dB** noisy to **13.16 dB** after the classic spectral gate (**+5.49 dB** on this constructed mixture). This is a signal metric on one excerpt with generated stationary noise, not a perceptual speech-quality result. PESQ/STOI are optional and were not run. Functional audio is available in `data/librispeech-noisy-sample.wav` and `data/librispeech-spectral-gate-sample.wav`.

Optional metric adapters: install `pesq` and `pystoi` to use `optional_speech_metrics()`. Their scores still need suitable clean references, sampling-rate constraints, and perceptual interpretation.

## Neural training path and limits

`src/audio_enhancement.py` defines a small PyTorch mask network. For a reduced train/test run, `python -m src.prepare_pairs --output data/pairs --max-clips 24` downloads a compact LibriSpeech-derived sample and creates reproducible noisy/clean pairs; then `python -m src.train --pairs data/pairs --output results/masknet.pt --epochs 2` trains and evaluates it. The current CPU run uses 19 training and five held-out utterances, with mean validation SI-SDR 12.45 dB → 12.58 dB over two epochs. The small checkpoint and held-out audio are included. All 24 clips come from one LibriSpeech speaker and synthetic Gaussian noise, so these measurements are a narrow proof of concept—not a DNS benchmark or a claim of broad speech restoration. The CLI auto-selects CUDA when available (`--device cpu|cuda` is explicit); this reduced run is CPU-runnable, while larger curated corpora can use a Colab GPU. DNS Challenge material is large and assembled from sources with distinct terms; see [`data/DATASET-SOURCE.md`](data/DATASET-SOURCE.md) before selecting a training subset. The neural model's held-out audio is distinct from the original spectral-gate sample.

No PESQ/STOI improvement or speech restoration claim is made. Missing information cannot be reconstructed; a model can also remove desired speech or distort timbre. The earlier portfolio card claimed a DNS-trained transformer and PESQ 3.2; no supporting model or evaluation was found. This CrispAI package reports only its reproduced baseline and small paired-data experiment. No project license is selected pending confirmation of rights. See [`DEPLOYMENT.md`](DEPLOYMENT.md).
