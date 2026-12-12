"""Train the small paired-waveform MaskNet from a curated local dataset."""
import argparse
import json
from pathlib import Path

from src.audio_enhancement import render_validation_plot, train_from_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, help="Directory containing clean/ and noisy/ WAV folders")
    parser.add_argument("--output", default="results/masknet.pt", help="Model checkpoint path")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Use CUDA for larger paired corpora when available; the tiny demo runs on CPU")
    args = parser.parse_args()
    device = None if args.device == "auto" else args.device
    result = train_from_pairs(args.pairs, args.output, args.sample_rate, args.epochs, args.seed, device)
    checkpoint = Path(args.output)
    if not checkpoint.is_absolute():
        checkpoint = Path.cwd() / checkpoint
    project_root = Path(__file__).resolve().parents[1]
    plot_path = render_validation_plot(checkpoint.parent / "masknet-validation-audio",
                                       project_root / "assets" / "plots" / "audio-masknet-validation.png")
    result["validation_plot"] = str(plot_path.relative_to(project_root))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
