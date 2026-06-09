from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    data_dir: Path = Path("data")
    audio_dir: Path = Path("data/audio")
    dataset_path: Path = Path("data/dataset.jsonl")
    dataset_csv_path: Path = Path("data/dataset.csv")
    dictionary_csv_path: Path = Path("data/dictionary.csv")
    sample_rate: int = 16000
    whisper_model: str = "small"
    whisper_device: str = "auto"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
