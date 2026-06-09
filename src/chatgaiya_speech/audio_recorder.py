from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


class AudioRecorder:
    def __init__(self, audio_dir: Path, sample_rate: int = 16000) -> None:
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.audio_dir.mkdir(parents=True, exist_ok=True)

    def record(self, seconds: float, file_id: str | None = None) -> Path:
        if seconds <= 0:
            raise ValueError("recording duration must be greater than zero")

        file_id = file_id or str(uuid.uuid4())
        output_path = self.audio_dir / f"{file_id}.wav"
        frames = int(seconds * self.sample_rate)

        audio = sd.rec(
            frames,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()

        audio = np.asarray(audio).reshape(-1)
        sf.write(output_path, audio, self.sample_rate)
        return output_path

    def import_audio(self, source_path: Path, file_id: str | None = None) -> Path:
        source_path = Path(source_path)
        if not source_path.exists():
            raise FileNotFoundError(f"audio file not found: {source_path}")

        file_id = file_id or str(uuid.uuid4())
        suffix = source_path.suffix.lower() or ".wav"
        output_path = self.audio_dir / f"{file_id}{suffix}"
        shutil.copy2(source_path, output_path)
        return output_path
