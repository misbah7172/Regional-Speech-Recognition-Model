from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DatasetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    speech_category: str = Field(default="Chatgaiya", min_length=1)
    audio_path: str = Field(min_length=1)
    ctg_text: str = Field(min_length=1)
    bn_text: str = Field(min_length=1)
    en_text: str = Field(min_length=1)
    asr_output: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    verified: bool
    timestamp: datetime


class ASRResult(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    device: str
    model_name: str


class DictionaryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    speech_category: str = Field(default="Chatgaiya", min_length=1)
    ctg_term: str = Field(min_length=1)
    bn_meaning: str = ""
    en_meaning: str = ""
    pronunciation: str = ""
    part_of_speech: str = ""
    example_ctg: str = ""
    example_bn: str = ""
    example_en: str = ""
    notes: str = ""
    source_record_id: str = ""
    created_at: datetime
    updated_at: datetime
