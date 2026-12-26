# CrispAI

<p align="justify">Speech noise reduction you can check by ear: a pretrained RNNoise model and a spectral gating baseline, a Gradio app, and a reproducible evaluation against clean references. No paid API, no GPU and no model download beyond the Python packages.</p>

![CrispAI application](showcase/assets/app-results.png)

## Run
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                      # upload, record, or create a demo mix
python -m src.evaluation.benchmark # regenerate results and showcase audio
python -m pytest -q
```
Notebook: [notebooks/project_experiment.ipynb](notebooks/project_experiment.ipynb) or [open in Colab](https://colab.research.google.com/github/Aayushx9/CrispAI/blob/main/notebooks/project_experiment.ipynb).

### Supported platforms
| Platform | RNNoise wheel | Status |
|---|---|---|
| Linux x86_64, Python 3.12 | 0.4.6 | Tested |
| Linux aarch64, Windows x86_64 | 0.4.6 | Wheel resolves, not run |
| macOS 15 / macOS 14 | 0.4.3 / 0.3.8 | Wheel resolves, not run on a Mac |
| macOS 13 or older | none | RNNoise unavailable; only the spectral gate works |

The code loads the native library inside `pyrnnoise` directly, so differences in its Python wrapper do not matter. If tests report that RNNoise is not installed, check the output of `pip install -r requirements.txt`.

## Results
Mean of 96 mixtures (8 clips, 4 noises, 0, 5 and 10 dB).

| Method | SI-SDR (dB) | STOI | PESQ (wb) | Seconds per audio second |
|---|---|---|---|---|
| RNNoise (neural) | 9.89 | 0.911 | 1.585 | 0.0744 |
| Spectral gate (DSP baseline) | 6.12 | 0.860 | 1.278 | 0.0023 |
| Unprocessed | 5.00 | 0.855 | 1.201 | n/a |

RNNoise is used as released. This project did not train it.

## Documentation
[Architecture](docs/ARCHITECTURE.md) · [Data and evaluation](docs/DATA.md) · [Changelog](CHANGELOG.md) · [Test report](TEST_REPORT.md)

## Limitations and future work
Small test set, additive noise only, no reverberation and no listening study. Next: a larger held-out set, reverberant conditions, and comparison with a larger pretrained model.

## License
Code: MIT ([LICENSE](LICENSE)). RNNoise is by Xiph.Org under a BSD licence. Audio samples have their own terms, see [docs/DATA.md](docs/DATA.md).
