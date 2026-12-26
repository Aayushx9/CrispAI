# Architecture
`app.py`, the notebook and the benchmark share `src/`.

| Module | Role |
|---|---|
| `processing/audio.py` | Validation (30 MB, 120 s, 8 to 192 kHz), mono mixing, resampling |
| `models/enhancers.py` | RNNoise wrapper with delay compensation; spectral gate |
| `core/pipeline.py` | Single enhancement path, plots and timing |
| `evaluation/` | SI-SDR, STOI, PESQ, mixing and benchmark |

Output is mono at the input sample rate. RNNoise internally runs at 48 kHz. Strength blends the enhanced and original signals for RNNoise, and scales attenuation for the gate.

RNNoise is called through its C interface (`rnnoise_create`, `rnnoise_process_frame`) using `ctypes`. `pyrnnoise` supplies the compiled library only.
