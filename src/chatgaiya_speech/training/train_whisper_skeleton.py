from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whisper fine-tuning skeleton.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--output-dir", type=Path, default=Path("models/whisper-ctg"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.manifest.exists():
        raise FileNotFoundError(f"manifest not found: {args.manifest}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Training skeleton ready.")
    print(f"Manifest: {args.manifest}")
    print(f"Base model: {args.base_model}")
    print(f"Output dir: {args.output_dir}")
    print("Add transformers/datasets training code after dataset size and labeling policy stabilize.")


if __name__ == "__main__":
    main()
