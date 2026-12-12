import numpy as np
import pytest

from src.audio_enhancement import make_tone_fixture, spectral_gate, si_sdr
from src.prepare_pairs import mix_with_gaussian_noise


def test_waveform_pipeline_and_sdr_are_finite():
    clean, noisy, sr = make_tone_fixture(duration=1.0, seed=8)
    enhanced = spectral_gate(noisy, sr)
    assert enhanced.shape == noisy.shape
    assert np.isfinite(enhanced).all()
    assert si_sdr(clean, enhanced) > si_sdr(clean, noisy)


def test_invalid_waveforms_rejected():
    with pytest.raises(ValueError): spectral_gate(np.array([0.0, 1.0]), 16000)
    with pytest.raises(ValueError): si_sdr(np.zeros(5), np.zeros(4))


def test_pair_noise_mixing_is_seeded_and_hits_requested_snr():
    clean = (0.2 * np.sin(2 * np.pi * 210 * np.arange(8000) / 16000)).astype(np.float32)
    first = mix_with_gaussian_noise(clean, snr_db=10, seed=42)
    second = mix_with_gaussian_noise(clean, snr_db=10, seed=42)
    np.testing.assert_array_equal(first, second)
    noise = first - clean
    measured = 20 * np.log10(np.sqrt(np.mean(clean ** 2)) / np.sqrt(np.mean(noise ** 2)))
    assert measured == pytest.approx(10, abs=.05)


def test_optional_torch_mask_network_training_and_inference():
    torch = pytest.importorskip("torch")
    from src.audio_enhancement import MaskNet, enhance_with_masknet, train_masknet
    torch.set_num_threads(1)
    noisy = np.abs(np.random.default_rng(2).normal(size=(2, 1, 24, 20))).astype("float32")
    clean = noisy * .55
    model, losses = train_masknet(noisy, clean, epochs=1)
    assert len(losses) == 1 and np.isfinite(losses[0])
    assert isinstance(model, MaskNet)
    _, waveform, sr = make_tone_fixture(duration=.5, seed=3)
    enhanced = enhance_with_masknet(waveform, sr, model)
    assert enhanced.shape == waveform.shape


def test_audio_file_loading_and_paired_training_workflow(tmp_path):
    pytest.importorskip("torch")
    import soundfile as sf
    from src.audio_enhancement import (load_audio, load_masknet_checkpoint,
        render_validation_plot, train_from_pairs)
    clean_dir, noisy_dir = tmp_path / "clean", tmp_path / "noisy"
    clean_dir.mkdir(); noisy_dir.mkdir()
    for seed in range(4):
        clean, noisy, sr = make_tone_fixture(duration=.6, seed=seed)
        sf.write(clean_dir / f"pair-{seed}.wav", clean, sr)
        sf.write(noisy_dir / f"pair-{seed}.wav", noisy, sr)
    loaded, rate = load_audio(clean_dir / "pair-0.wav", sample_rate=16000)
    assert rate == 16000 and loaded.ndim == 1 and len(loaded) > 1000
    checkpoint = tmp_path / "model.pt"
    report = train_from_pairs(tmp_path, checkpoint, epochs=1, seed=9)
    assert checkpoint.exists() and checkpoint.with_suffix(".json").exists()
    reloaded = load_masknet_checkpoint(checkpoint)
    assert reloaded.training is False
    assert (tmp_path / "masknet-validation-audio" / "enhanced.wav").exists()
    assert report["train_files"] == 3 and report["validation_files"] == 1
    assert np.isfinite(report["mean_validation_si_sdr_output_db"])
    plot = render_validation_plot(tmp_path / "masknet-validation-audio", tmp_path / "validation.png")
    assert plot.exists() and plot.stat().st_size > 1000
