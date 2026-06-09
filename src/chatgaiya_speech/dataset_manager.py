from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from chatgaiya_speech.models import ASRResult, DatasetRecord
from chatgaiya_speech.storage import JSONLStorage
from chatgaiya_speech.validation_engine import ValidationEngine


class DatasetManager:
    def __init__(
        self,
        storage: JSONLStorage,
        validator: ValidationEngine | None = None,
    ) -> None:
        self.storage = storage
        self.validator = validator or ValidationEngine()

    def create_verified_record(
        self,
        audio_path: Path,
        asr_result: ASRResult,
        ctg_text: str,
        bn_text: str,
        en_text: str,
        speech_category: str = "Chatgaiya",
        record_id: str | None = None,
    ) -> DatasetRecord:
        record_id = record_id or str(uuid.uuid4())
        if self.storage.contains_id(record_id):
            raise ValueError(f"duplicate record id: {record_id}")

        record = DatasetRecord(
            id=record_id,
            speech_category=speech_category.strip(),
            audio_path=str(Path(audio_path)),
            ctg_text=ctg_text.strip(),
            bn_text=bn_text.strip(),
            en_text=en_text.strip(),
            asr_output=asr_result.text.strip(),
            confidence=asr_result.confidence,
            verified=True,
            timestamp=datetime.now(timezone.utc),
        )
        return self.validator.validate_record(record)

    def save(self, record: DatasetRecord) -> None:
        self.storage.append(self.validator.validate_record(record))

    def save_and_sync_csv(self, record: DatasetRecord, csv_path: Path) -> None:
        self.save(record)
        self.sync_csv(csv_path)

    def sync_csv(self, csv_path: Path) -> Path:
        self.storage.write_csv_snapshot(csv_path)
        return Path(csv_path)

    def list_records(self) -> list[DatasetRecord]:
        return self.storage.read_all()

    def export_huggingface_format(self, output_dir: Path) -> Path:
        output_dir = Path(output_dir)
        audio_dir = output_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = output_dir / "metadata.jsonl"

        with metadata_path.open("w", encoding="utf-8") as metadata:
            for record in self.list_records():
                if not record.verified:
                    continue

                source_audio = Path(record.audio_path)
                target_audio = audio_dir / source_audio.name
                if source_audio.resolve() != target_audio.resolve():
                    shutil.copy2(source_audio, target_audio)

                item = {
                    "audio": str(target_audio),
                    "speech_category": record.speech_category,
                    "ctg_text": record.ctg_text,
                    "bn_text": record.bn_text,
                    "en_text": record.en_text,
                    "asr_output": record.asr_output,
                    "confidence": record.confidence,
                    "id": record.id,
                    "timestamp": record.timestamp.isoformat(),
                }
                metadata.write(json.dumps(item, ensure_ascii=False) + "\n")

        return metadata_path
