from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chatgaiya_speech.asr_engine import WhisperASREngine
from chatgaiya_speech.audio_recorder import AudioRecorder
from chatgaiya_speech.config import PipelineConfig
from chatgaiya_speech.dataset_manager import DatasetManager
from chatgaiya_speech.storage import JSONLStorage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect one verified speech sample.")
    parser.add_argument("--audio-path", type=Path, default=None)
    parser.add_argument("--record-seconds", type=float, default=None)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset.jsonl"))
    parser.add_argument("--audio-dir", type=Path, default=Path("data/audio"))
    parser.add_argument("--model", default="small", choices=["tiny", "base", "small", "medium"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--speech-category", default="Chatgaiya")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        audio_dir=args.audio_dir,
        dataset_path=args.dataset,
        dataset_csv_path=args.dataset.with_suffix(".csv"),
        whisper_model=args.model,
        whisper_device=args.device,
    )
    config.ensure_dirs()

    record_id = str(uuid.uuid4())
    recorder = AudioRecorder(config.audio_dir, sample_rate=config.sample_rate)

    if args.audio_path:
        audio_path = recorder.import_audio(args.audio_path, file_id=record_id)
    elif args.record_seconds:
        audio_path = recorder.record(args.record_seconds, file_id=record_id)
    else:
        raise SystemExit("provide --audio-path or --record-seconds")

    asr = WhisperASREngine(model_name=config.whisper_model, device=config.whisper_device)
    asr_result = asr.transcribe(audio_path)

    print(f"Audio: {audio_path}")
    print(f"ASR device: {asr_result.device}")
    print(f"ASR output: {asr_result.text}")
    print(f"ASR confidence: {asr_result.confidence}")

    ctg_text = input(f"Correct {args.speech_category} speech text: ").strip()
    bn_text = input("Bangla translation: ").strip()
    en_text = input("English translation: ").strip()

    manager = DatasetManager(JSONLStorage(config.dataset_path))
    record = manager.create_verified_record(
        audio_path=audio_path,
        asr_result=asr_result,
        ctg_text=ctg_text,
        bn_text=bn_text,
        en_text=en_text,
        speech_category=args.speech_category,
        record_id=record_id,
    )
    manager.save_and_sync_csv(record, config.dataset_csv_path)
    print(f"Saved verified record: {record.id}")
    print(f"Updated CSV dataset: {config.dataset_csv_path}")


if __name__ == "__main__":
    main()
