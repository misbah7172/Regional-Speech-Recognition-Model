from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import whisper

from chatgaiya_speech.models import ASRResult


class WhisperASREngine:
    def __init__(self, model_name: str = "small", device: str = "auto") -> None:
        self.model_name = model_name
        self.requested_device = os.getenv("WHISPER_DEVICE", device)
        self.device = self._resolve_device(self.requested_device)
        self.model = self._load_model(self.device)

    def transcribe(self, audio_path: Path) -> ASRResult:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"audio file not found: {audio_path}")

        audio = self._load_audio_without_ffmpeg(audio_path)

        try:
            result = self.model.transcribe(
                audio,
                fp16=self.device == "cuda",
                verbose=False,
            )
        except RuntimeError as exc:
            if self.device == "cuda" and self._looks_like_cuda_oom(exc):
                self.device = "cpu"
                self.model = self._load_model("cpu")
                result = self.model.transcribe(audio, fp16=False, verbose=False)
            else:
                raise

        text = str(result.get("text", "")).strip()
        confidence = self._estimate_confidence(result)
        return ASRResult(
            text=text,
            confidence=confidence,
            device=self.device,
            model_name=self.model_name,
        )

    def _load_model(self, device: str):
        return whisper.load_model(self.model_name, device=device)

    @staticmethod
    def _load_audio_without_ffmpeg(audio_path: Path) -> np.ndarray:
        try:
            audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
        except Exception as exc:
            raise RuntimeError(
                "Could not read audio with soundfile. For compressed imports such as "
                "mp3/m4a, install ffmpeg or convert the file to wav/flac first."
            ) from exc

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        if sample_rate != whisper.audio.SAMPLE_RATE:
            audio = WhisperASREngine._resample_linear(
                audio,
                source_rate=sample_rate,
                target_rate=whisper.audio.SAMPLE_RATE,
            )

        return np.asarray(audio, dtype=np.float32)

    @staticmethod
    def _resample_linear(
        audio: np.ndarray,
        source_rate: int,
        target_rate: int,
    ) -> np.ndarray:
        if audio.size == 0:
            return audio.astype(np.float32)

        duration = audio.shape[0] / float(source_rate)
        target_length = max(1, int(round(duration * target_rate)))
        source_positions = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
        target_positions = np.linspace(0.0, duration, num=target_length, endpoint=False)
        return np.interp(target_positions, source_positions, audio).astype(np.float32)

    @staticmethod
    def _resolve_device(device: str) -> str:
        normalized = device.lower()
        if normalized == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if normalized == "cuda" and not torch.cuda.is_available():
            return "cpu"
        if normalized not in {"cuda", "cpu"}:
            raise ValueError("device must be auto, cuda, or cpu")
        return normalized

    @staticmethod
    def _looks_like_cuda_oom(exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return "out of memory" in message or "cuda" in message and "memory" in message

    @staticmethod
    def _estimate_confidence(result: dict) -> float:
        segments = result.get("segments") or []
        if not segments:
            return 0.0

        scores: list[float] = []
        for segment in segments:
            no_speech_prob = float(segment.get("no_speech_prob", 0.0))
            avg_logprob = float(segment.get("avg_logprob", -2.0))
            logprob_score = max(0.0, min(1.0, (avg_logprob + 2.0) / 2.0))
            speech_score = max(0.0, min(1.0, 1.0 - no_speech_prob))
            scores.append((logprob_score + speech_score) / 2.0)

        return round(sum(scores) / len(scores), 4)
