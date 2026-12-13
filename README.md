# CrispAI — Speech Enhancement Research Prototype

> **Project website: [CrispAI on GitHub Pages](https://aayushx9.github.io/CrispAI/)** — verified live (HTTP 200; title matched on 2026-12-12).  
> Repository: [Aayushx9/CrispAI](https://github.com/Aayushx9/CrispAI)

CrispAI provides audio loading and analysis, an interpretable STFT spectral-gate baseline, and a compact PyTorch spectrogram-mask network trained on paired clean/noisy audio. The interactive app accepts audio uploads, plays or downloads the enhanced result, displays a before/after waveform, and computes SI-SDR when an aligned clean reference is supplied.

![CrispAI Gradio app after processing a held-out noisy and clean audio pair](assets/screenshots/interactive-demo.png)

## Features and workflow

- Upload noisy audio and optionally an aligned clean reference.
- Select the trained MaskNet checkpoint or the spectral-gate baseline.
- Listen to and download the enhanced WAV; inspect waveform and reference SI-SDR.
- Reproduce the audio fixture, paired-data training, and held-out evaluation from Python.
- Run CPU for the reduced experiment; a CUDA/Colab GPU can accelerate larger experiments.

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # reproduce baseline audio and plots
python -m src.app                  # launch at http://127.0.0.1:7860
python -m pytest -q
```

To retrain the reduced paired model:

```bash
python -m src.prepare_pairs --output data/pairs --max-clips 24
python -m src.train --pairs data/pairs --output results/masknet.pt --epochs 2
```

## Notebook

- Full executable notebook: [`notebooks/FULL_NOTEBOOK_CrispAI.ipynb`](notebooks/FULL_NOTEBOOK_CrispAI.ipynb)
- [Google Colab link — pending upload of this notebook to the repository](https://colab.research.google.com/github/Aayushx9/CrispAI/blob/main/notebooks/FULL_NOTEBOOK_CrispAI.ipynb)

The notebook prepares the paired sample, trains/evaluates the network, and launches the same interface. Colab sharing uses a temporary tunnel that ends with the runtime; it is not permanent hosting.

## Results and limitations

On the six-second constructed speech/noise fixture, SI-SDR changed from **7.67 dB** noisy to **13.16 dB** after the spectral gate (**+5.49 dB** for that mixture). The small MaskNet run used 19 training and five held-out utterances from one speaker; mean validation SI-SDR changed from **12.45 dB** to **12.58 dB** over two epochs. Neither result is a perceptual quality measure or broad restoration claim. PESQ/STOI were not run. Models can remove desired speech or distort timbre; they cannot reconstruct missing information.

## Dataset attribution, credits, and license

The included LibriSpeech sample is from OpenSLR SLR12 / the OpenSLR Hugging Face mirror, identified as **CC BY 4.0**. Attribution and the compact training mirror details are in [`data/DATASET-SOURCE.md`](data/DATASET-SOURCE.md). All 24 reduced training clips come from one speaker and use seeded synthetic Gaussian noise; no full DNS corpus is bundled, and DNS source files have distinct licensing terms. The project credits Aayush Bharadwaj; no project license has been selected. GitHub Pages is a static project presentation, not an audio inference host.
