from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chatgaiya_speech.dataset_manager import DatasetManager
from chatgaiya_speech.storage import JSONLStorage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export verified records to HF-style layout.")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("exports/hf_dataset"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manager = DatasetManager(JSONLStorage(args.dataset))
    metadata_path = manager.export_huggingface_format(args.output_dir)
    print(f"Exported metadata: {metadata_path}")


if __name__ == "__main__":
    main()
