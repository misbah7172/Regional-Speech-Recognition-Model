from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from chatgaiya_speech.models import DatasetRecord


class JSONLStorage:
    def __init__(self, dataset_path: Path) -> None:
        self.dataset_path = Path(dataset_path)
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: DatasetRecord) -> None:
        with self.dataset_path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")

    def read_all(self) -> list[DatasetRecord]:
        if not self.dataset_path.exists():
            return []

        records: list[DatasetRecord] = []
        with self.dataset_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(DatasetRecord.model_validate_json(line))
                except Exception as exc:
                    raise ValueError(
                        f"invalid JSONL record at {self.dataset_path}:{line_number}"
                    ) from exc
        return records

    def iter_records(self) -> Iterable[DatasetRecord]:
        yield from self.read_all()

    def contains_id(self, record_id: str) -> bool:
        return any(record.id == record_id for record in self.iter_records())

    def write_snapshot(self, output_path: Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [record.model_dump(mode="json") for record in self.read_all()]
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def write_csv_snapshot(self, output_path: Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        records = self.read_all()
        fieldnames = [
            "id",
            "speech_category",
            "audio_path",
            "ctg_text",
            "bn_text",
            "en_text",
            "asr_output",
            "confidence",
            "verified",
            "timestamp",
        ]

        with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                writer.writerow(record.model_dump(mode="json"))
