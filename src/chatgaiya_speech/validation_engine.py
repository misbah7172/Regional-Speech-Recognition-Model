from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from chatgaiya_speech.models import DatasetRecord


class ValidationEngine:
    def validate_record(self, record: DatasetRecord) -> DatasetRecord:
        try:
            validated = DatasetRecord.model_validate(record)
        except ValidationError:
            raise

        self._validate_audio_path(validated.audio_path)
        self._validate_verified_labels(validated)
        return validated

    @staticmethod
    def _validate_audio_path(audio_path: str) -> None:
        path = Path(audio_path)
        if not path.exists():
            raise ValueError(f"audio file does not exist: {audio_path}")
        if path.suffix.lower() not in {".wav", ".mp3", ".m4a", ".flac", ".ogg"}:
            raise ValueError(f"unsupported audio extension: {path.suffix}")

    @staticmethod
    def _validate_verified_labels(record: DatasetRecord) -> None:
        if not record.verified:
            raise ValueError("record must be verified before saving")

        required_fields = {
            "speech_category": record.speech_category,
            "ctg_text": record.ctg_text,
            "bn_text": record.bn_text,
            "en_text": record.en_text,
        }
        empty = [field for field, value in required_fields.items() if not value.strip()]
        if empty:
            raise ValueError(f"verified record has empty label fields: {', '.join(empty)}")
