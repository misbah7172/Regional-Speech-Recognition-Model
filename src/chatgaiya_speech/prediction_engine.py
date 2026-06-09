from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chatgaiya_speech.asr_engine import WhisperASREngine
from chatgaiya_speech.models import DatasetRecord


@dataclass(frozen=True)
class PredictionMatch:
    record: DatasetRecord
    similarity: float


@dataclass(frozen=True)
class SpeechPrediction:
    bn_text: str
    en_text: str
    ctg_text: str
    confidence: float
    matches: list[PredictionMatch]


class DatasetPredictionEngine:
    def __init__(
        self,
        records: list[DatasetRecord],
        speech_category: str | None = None,
    ) -> None:
        self.records = [
            record
            for record in records
            if record.verified
            and (
                not speech_category
                or speech_category == "All"
                or record.speech_category.lower() == speech_category.strip().lower()
            )
        ]

    def predict_from_audio(self, audio_path: Path, top_k: int = 3) -> SpeechPrediction:
        if not self.records:
            raise ValueError("no verified dataset records available for prediction")

        query_audio = WhisperASREngine._load_audio_without_ffmpeg(Path(audio_path))
        query_features = self._audio_fingerprint(query_audio)

        matches: list[PredictionMatch] = []
        for record in self.records:
            record_path = Path(record.audio_path)
            if not record_path.exists():
                continue
            record_audio = WhisperASREngine._load_audio_without_ffmpeg(record_path)
            record_features = self._audio_fingerprint(record_audio)
            similarity = self._cosine_similarity(query_features, record_features)
            matches.append(PredictionMatch(record=record, similarity=similarity))

        if not matches:
            raise ValueError("verified records exist, but their audio files were not found")

        matches.sort(key=lambda item: item.similarity, reverse=True)
        top_matches = matches[: max(1, top_k)]
        best = top_matches[0]

        return SpeechPrediction(
            bn_text=best.record.bn_text,
            en_text=best.record.en_text,
            ctg_text=best.record.ctg_text,
            confidence=round(max(0.0, min(1.0, best.similarity)), 4),
            matches=top_matches,
        )

    @staticmethod
    def _audio_fingerprint(audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size == 0:
            return np.zeros(80, dtype=np.float32)

        peak = float(np.max(np.abs(audio)))
        if peak > 0:
            audio = audio / peak

        frame_size = 512
        hop_size = 256
        if audio.size < frame_size:
            audio = np.pad(audio, (0, frame_size - audio.size))

        frames = []
        for start in range(0, audio.size - frame_size + 1, hop_size):
            frame = audio[start : start + frame_size]
            windowed = frame * np.hanning(frame_size)
            spectrum = np.abs(np.fft.rfft(windowed))
            frames.append(spectrum)

        if not frames:
            return np.zeros(80, dtype=np.float32)

        spectrogram = np.stack(frames)
        bands = np.array_split(spectrogram, 40, axis=1)
        band_energy = np.stack([np.log1p(band.mean(axis=1)) for band in bands], axis=1)

        mean_features = band_energy.mean(axis=0)
        std_features = band_energy.std(axis=0)
        features = np.concatenate([mean_features, std_features]).astype(np.float32)
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features

    @staticmethod
    def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator == 0:
            return 0.0
        return float(np.dot(left, right) / denominator)
