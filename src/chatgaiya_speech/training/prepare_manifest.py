from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    ROOT = Path(__file__).resolve().parents[3]
    SRC = ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

from chatgaiya_speech.storage import JSONLStorage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an ASR training manifest.")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/train_manifest.jsonl"))
    parser.add_argument(
        "--text-field",
        default="ctg_text",
        choices=["ctg_text", "bn_text", "en_text", "asr_output"],
    )
    parser.add_argument("--speech-category", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    storage = JSONLStorage(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for record in storage.read_all():
            if not record.verified:
                continue
            if (
                args.speech_category
                and record.speech_category.lower() != args.speech_category.lower()
            ):
                continue
            item = {
                "audio_filepath": record.audio_path,
                "speech_category": record.speech_category,
                "text": getattr(record, args.text_field),
                "record_id": record.id,
                "confidence": record.confidence,
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} manifest rows to {args.output}")


if __name__ == "__main__":
    main()
