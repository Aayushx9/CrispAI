import numpy as np
import pytest
import soundfile as sf
from app import make_demo
from src.core.pipeline import enhance
from src.evaluation.metrics import mix, si_sdr
from src.models.enhancers import METHODS

def wav(tmp_path, x, sr=16000):
    p = tmp_path / f"{len(list(tmp_path.iterdir()))}.wav"
    sf.write(p, x, sr)
    return str(p)

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sr", [8000, 16000, 44100])
def test_shape_and_rate_preserved(tmp_path, method, sr):
    x = 0.1 * np.random.default_rng(0).standard_normal((sr, 2))
    r = enhance(wav(tmp_path, x, sr), method)
    assert r["sr"] == sr and len(r["output"]) == sr and np.isfinite(r["output"]).all()
    assert r["notes"]

@pytest.mark.parametrize("method", METHODS)
def test_silence(tmp_path, method):
    assert np.abs(enhance(wav(tmp_path, np.zeros(16000)), method)["output"]).max() < 1e-3

def test_neural_improves_bundled_demo():
    noisy, clean = make_demo("AirConditioner", 0)
    m = enhance(noisy, reference=clean)["metrics"]
    assert m["enhanced"]["si_sdr"] > m["noisy"]["si_sdr"]

def test_mix_hits_requested_snr():
    g = np.random.default_rng(1)
    clean, noise = g.standard_normal(16000) * .1, g.standard_normal(16000)
    y, ref = mix(clean, noise, 7)
    assert 10 * np.log10(np.sum(ref ** 2) / np.sum((y - ref) ** 2)) == pytest.approx(7, abs=.01)
    assert si_sdr(ref, ref) > 60

def test_invalid_inputs(tmp_path):
    bad = tmp_path / "x.wav"; bad.write_bytes(b"not audio")
    for path, kw in [(str(bad), {}), (str(tmp_path / "missing.wav"), {}),
                     (wav(tmp_path, np.zeros(100)), {}), (wav(tmp_path, np.zeros(121 * 8000), 8000), {}),
                     (wav(tmp_path, np.zeros(16000)), {"method": "x"}), (wav(tmp_path, np.zeros(16000)), {"strength": 2})]:
        with pytest.raises(ValueError):
            enhance(path, **kw)

def test_missing_rnnoise_gives_clear_error(monkeypatch, tmp_path):
    from src.models import enhancers
    enhancers._library.cache_clear()
    monkeypatch.setattr(enhancers, "find_spec", lambda name: None)
    with pytest.raises(ValueError, match="not installed"):
        enhance(wav(tmp_path, np.zeros(16000)))
    enhancers._library.cache_clear()
