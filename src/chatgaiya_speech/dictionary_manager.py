from __future__ import annotations

import csv
import uuid
from datetime import datetime, timezone
from pathlib import Path

from chatgaiya_speech.models import DictionaryEntry


class DictionaryManager:
    fieldnames = [
        "id",
        "speech_category",
        "ctg_term",
        "bn_meaning",
        "en_meaning",
        "pronunciation",
        "part_of_speech",
        "example_ctg",
        "example_bn",
        "example_en",
        "notes",
        "source_record_id",
        "created_at",
        "updated_at",
    ]

    def __init__(self, dictionary_csv_path: Path) -> None:
        self.dictionary_csv_path = Path(dictionary_csv_path)
        self.dictionary_csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_file()

    def ensure_file(self) -> None:
        if not self.dictionary_csv_path.exists():
            with self.dictionary_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
                writer.writeheader()
            return

        with self.dictionary_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            existing_fieldnames = reader.fieldnames or []
            if existing_fieldnames == self.fieldnames:
                return
            rows = []
            for row in reader:
                if not row:
                    continue
                rows.append({field: row.get(field, "") for field in self.fieldnames})

        for row in rows:
            if not row.get("speech_category"):
                row["speech_category"] = "Chatgaiya"

        with self.dictionary_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def add_entry(
        self,
        ctg_term: str,
        speech_category: str = "Chatgaiya",
        bn_meaning: str = "",
        en_meaning: str = "",
        pronunciation: str = "",
        part_of_speech: str = "",
        example_ctg: str = "",
        example_bn: str = "",
        example_en: str = "",
        notes: str = "",
        source_record_id: str = "",
    ) -> DictionaryEntry:
        now = datetime.now(timezone.utc)
        entry = DictionaryEntry(
            id=str(uuid.uuid4()),
            speech_category=speech_category.strip(),
            ctg_term=ctg_term.strip(),
            bn_meaning=bn_meaning.strip(),
            en_meaning=en_meaning.strip(),
            pronunciation=pronunciation.strip(),
            part_of_speech=part_of_speech.strip(),
            example_ctg=example_ctg.strip(),
            example_bn=example_bn.strip(),
            example_en=example_en.strip(),
            notes=notes.strip(),
            source_record_id=source_record_id.strip(),
            created_at=now,
            updated_at=now,
        )
        self._append(entry)
        return entry

    def list_entries(self) -> list[DictionaryEntry]:
        self.ensure_file()
        entries: list[DictionaryEntry] = []
        with self.dictionary_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not row or not row.get("id"):
                    continue
                entries.append(DictionaryEntry.model_validate(row))
        return entries

    def search(
        self,
        query: str,
        speech_category: str | None = None,
    ) -> list[DictionaryEntry]:
        query = query.strip().lower()
        entries = self._filter_by_category(self.list_entries(), speech_category)
        if not query:
            return entries

        matches: list[DictionaryEntry] = []
        for entry in entries:
            haystack = " ".join(
                [
                    entry.speech_category,
                    entry.ctg_term,
                    entry.bn_meaning,
                    entry.en_meaning,
                    entry.pronunciation,
                    entry.example_ctg,
                    entry.example_bn,
                    entry.example_en,
                    entry.notes,
                ]
            ).lower()
            if query in haystack:
                matches.append(entry)
        return matches

    def find_terms_in_text(
        self,
        ctg_text: str,
        speech_category: str | None = None,
    ) -> list[DictionaryEntry]:
        normalized_text = f" {ctg_text.lower()} "
        matches: list[DictionaryEntry] = []
        for entry in self._filter_by_category(self.list_entries(), speech_category):
            term = entry.ctg_term.lower().strip()
            if term and term in normalized_text:
                matches.append(entry)
        return matches

    @staticmethod
    def _filter_by_category(
        entries: list[DictionaryEntry],
        speech_category: str | None,
    ) -> list[DictionaryEntry]:
        if not speech_category or speech_category == "All":
            return entries
        normalized = speech_category.strip().lower()
        return [entry for entry in entries if entry.speech_category.lower() == normalized]

    def _append(self, entry: DictionaryEntry) -> None:
        self.ensure_file()
        with self.dictionary_csv_path.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            writer.writerow(entry.model_dump(mode="json"))
