from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chatgaiya_speech.asr_engine import WhisperASREngine
from chatgaiya_speech.audio_recorder import AudioRecorder
from chatgaiya_speech.config import PipelineConfig
from chatgaiya_speech.dataset_manager import DatasetManager
from chatgaiya_speech.dictionary_manager import DictionaryManager
from chatgaiya_speech.models import ASRResult
from chatgaiya_speech.prediction_engine import DatasetPredictionEngine
from chatgaiya_speech.storage import JSONLStorage


st.set_page_config(
    page_title="Regional Speech Dataset",
    page_icon=None,
    layout="wide",
)

DEFAULT_SPEECH_CATEGORIES = ["Chatgaiya", "Sylhet"]


def get_config() -> PipelineConfig:
    return PipelineConfig(
        data_dir=ROOT / "data",
        audio_dir=ROOT / "data" / "audio",
        dataset_path=ROOT / "data" / "dataset.jsonl",
        dataset_csv_path=ROOT / "data" / "dataset.csv",
        dictionary_csv_path=ROOT / "data" / "dictionary.csv",
        whisper_model=st.session_state.get("whisper_model", "small"),
        whisper_device=st.session_state.get("whisper_device", "auto"),
    )


def get_manager(config: PipelineConfig) -> DatasetManager:
    return DatasetManager(JSONLStorage(config.dataset_path))


def get_dictionary_manager(config: PipelineConfig) -> DictionaryManager:
    return DictionaryManager(config.dictionary_csv_path)


@st.cache_resource(show_spinner=False)
def get_asr_engine(model_name: str, device: str) -> WhisperASREngine:
    return WhisperASREngine(model_name=model_name, device=device)


def reset_current_sample() -> None:
    for key in [
        "current_record_id",
        "current_audio_path",
        "current_asr_text",
        "current_asr_confidence",
        "current_asr_device",
        "current_asr_model",
    ]:
        st.session_state.pop(key, None)


def reset_test_sample() -> None:
    for key in [
        "test_audio_path",
        "prediction_bn_text",
        "prediction_en_text",
        "prediction_ctg_text",
        "prediction_confidence",
        "prediction_matches",
    ]:
        st.session_state.pop(key, None)


def store_asr_result(result: ASRResult) -> None:
    st.session_state.current_asr_text = result.text
    st.session_state.current_asr_confidence = result.confidence
    st.session_state.current_asr_device = result.device
    st.session_state.current_asr_model = result.model_name


def current_asr_result(config: PipelineConfig) -> ASRResult:
    return ASRResult(
        text=st.session_state.get("current_asr_text", ""),
        confidence=float(st.session_state.get("current_asr_confidence", 0.0)),
        device=st.session_state.get("current_asr_device", config.whisper_device),
        model_name=st.session_state.get("current_asr_model", config.whisper_model),
    )


def records_dataframe(manager: DatasetManager) -> pd.DataFrame:
    rows = [record.model_dump(mode="json") for record in manager.list_records()]
    if not rows:
        return pd.DataFrame(
            columns=[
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
        )
    return pd.DataFrame(rows)


def dictionary_dataframe(dictionary: DictionaryManager) -> pd.DataFrame:
    rows = [entry.model_dump(mode="json") for entry in dictionary.list_entries()]
    if not rows:
        return pd.DataFrame(columns=DictionaryManager.fieldnames)
    return pd.DataFrame(rows)


def speech_categories(
    manager: DatasetManager | None = None,
    dictionary: DictionaryManager | None = None,
) -> list[str]:
    categories = set(DEFAULT_SPEECH_CATEGORIES)
    if manager:
        categories.update(record.speech_category for record in manager.list_records())
    if dictionary:
        categories.update(entry.speech_category for entry in dictionary.list_entries())
    return sorted(category for category in categories if category.strip())


def select_speech_category(
    label: str,
    key: str,
    categories: list[str],
    include_all: bool = False,
) -> str:
    options = (["All"] if include_all else []) + categories + ["Add new category"]
    choice = st.selectbox(label, options=options, key=f"{key}_choice")
    if choice != "Add new category":
        return choice

    custom = st.text_input("New speech category name", key=f"{key}_custom").strip()
    if custom:
        return custom
    return "All" if include_all else categories[0]


def render_sidebar(config: PipelineConfig, manager: DatasetManager) -> None:
    with st.sidebar:
        st.header("Settings")
        st.selectbox(
            "Whisper model",
            options=["tiny", "base", "small", "medium"],
            index=["tiny", "base", "small", "medium"].index(config.whisper_model),
            key="whisper_model",
        )
        st.selectbox(
            "Device",
            options=["auto", "cuda", "cpu"],
            index=["auto", "cuda", "cpu"].index(config.whisper_device),
            key="whisper_device",
        )

        st.divider()
        st.caption("Storage")
        st.code(str(config.dataset_path), language="text")
        st.code(str(config.dataset_csv_path), language="text")
        st.code(str(config.dictionary_csv_path), language="text")

        if st.button("Sync CSV now", use_container_width=True):
            manager.sync_csv(config.dataset_csv_path)
            st.success("CSV synced.")


def render_collect_tab(
    config: PipelineConfig,
    manager: DatasetManager,
    dictionary: DictionaryManager,
) -> None:
    recorder = AudioRecorder(config.audio_dir, sample_rate=config.sample_rate)
    speech_category = select_speech_category(
        "Speech category",
        "collect_speech_category",
        speech_categories(manager, dictionary),
    )

    left, right = st.columns([0.38, 0.62], gap="large")

    with left:
        st.subheader("Audio")
        record_seconds = st.number_input(
            "Record seconds",
            min_value=1.0,
            max_value=120.0,
            value=8.0,
            step=1.0,
        )
        if st.button("Record microphone", type="primary", use_container_width=True):
            reset_current_sample()
            record_id = str(uuid.uuid4())
            with st.spinner("Recording..."):
                audio_path = recorder.record(record_seconds, file_id=record_id)
            st.session_state.current_record_id = record_id
            st.session_state.current_audio_path = str(audio_path)
            st.success("Audio recorded.")

        upload = st.file_uploader(
            "Upload audio",
            type=["wav", "flac", "ogg", "mp3", "m4a"],
        )
        if upload and st.button("Import uploaded audio", use_container_width=True):
            reset_current_sample()
            record_id = str(uuid.uuid4())
            upload_dir = config.data_dir / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            upload_path = upload_dir / upload.name
            upload_path.write_bytes(upload.getbuffer())
            audio_path = recorder.import_audio(upload_path, file_id=record_id)
            st.session_state.current_record_id = record_id
            st.session_state.current_audio_path = str(audio_path)
            st.success("Audio imported.")

        audio_path_text = st.session_state.get("current_audio_path")
        if audio_path_text:
            audio_path = Path(audio_path_text)
            st.audio(str(audio_path))
            st.caption(str(audio_path))

    with right:
        st.subheader("Transcription")
        has_audio = bool(st.session_state.get("current_audio_path"))
        if st.button("Run Whisper ASR", disabled=not has_audio, use_container_width=True):
            engine = get_asr_engine(config.whisper_model, config.whisper_device)
            with st.spinner("Transcribing..."):
                result = engine.transcribe(Path(st.session_state.current_audio_path))
            store_asr_result(result)
            st.success("ASR complete.")

        st.text_area(
            "Rough ASR guess",
            value=st.session_state.get("current_asr_text", ""),
            height=140,
            disabled=True,
        )
        metric_cols = st.columns(3)
        metric_cols[0].metric(
            "Confidence",
            f"{float(st.session_state.get('current_asr_confidence', 0.0)):.3f}",
        )
        metric_cols[1].metric("Device", st.session_state.get("current_asr_device", "-"))
        metric_cols[2].metric("Model", st.session_state.get("current_asr_model", "-"))

    st.divider()
    st.subheader("Verified Labels")
    ctg_text = st.text_area(
        f"Correct {speech_category} speech text",
        height=90,
        key="label_ctg_text",
    )
    bn_text = st.text_area("Bangla translation", height=90, key="label_bn_text")
    en_text = st.text_area("English translation", height=90, key="label_en_text")

    matches = (
        dictionary.find_terms_in_text(ctg_text, speech_category=speech_category)
        if ctg_text.strip()
        else []
    )
    with st.expander("Dictionary helper", expanded=bool(matches)):
        if matches:
            st.dataframe(
                pd.DataFrame([entry.model_dump(mode="json") for entry in matches])[
                    ["ctg_term", "bn_meaning", "en_meaning", "pronunciation", "part_of_speech"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("Type regional speech text to see matching dictionary terms.")

        helper_cols = st.columns(3)
        new_term = helper_cols[0].text_input("New CTG term", key="quick_dict_ctg")
        new_bn = helper_cols[1].text_input("Bangla meaning", key="quick_dict_bn")
        new_en = helper_cols[2].text_input("English meaning", key="quick_dict_en")
        if st.button("Add term to dictionary", disabled=not new_term.strip()):
            dictionary.add_entry(
                ctg_term=new_term,
                speech_category=speech_category,
                bn_meaning=new_bn,
                en_meaning=new_en,
                example_ctg=ctg_text,
                example_bn=bn_text,
                example_en=en_text,
                source_record_id=st.session_state.get("current_record_id", ""),
            )
            st.success("Dictionary term added.")

    can_save = bool(
        st.session_state.get("current_audio_path")
        and ctg_text.strip()
        and bn_text.strip()
        and en_text.strip()
    )

    if st.button("Validate and save sample", disabled=not can_save, type="primary"):
        try:
            record = manager.create_verified_record(
                audio_path=Path(st.session_state.current_audio_path),
                asr_result=current_asr_result(config),
                ctg_text=ctg_text,
                bn_text=bn_text,
                en_text=en_text,
                speech_category=speech_category,
                record_id=st.session_state.get("current_record_id"),
            )
            manager.save_and_sync_csv(record, config.dataset_csv_path)
        except Exception as exc:
            st.error(str(exc))
        else:
            st.success(f"Saved record {record.id} and updated CSV.")
            reset_current_sample()
            st.rerun()


def render_dataset_tab(
    config: PipelineConfig,
    manager: DatasetManager,
    dictionary: DictionaryManager,
) -> None:
    df = records_dataframe(manager)
    manager.sync_csv(config.dataset_csv_path)
    category_filter = select_speech_category(
        "Dataset category filter",
        "dataset_speech_category",
        speech_categories(manager, dictionary),
        include_all=True,
    )
    if category_filter != "All" and not df.empty:
        df = df[df["speech_category"].str.lower() == category_filter.lower()]

    cols = st.columns(4)
    cols[0].metric("Total samples", len(df))
    cols[1].metric("Verified", int(df["verified"].sum()) if not df.empty else 0)
    cols[2].metric(
        "Avg confidence",
        f"{df['confidence'].astype(float).mean():.3f}" if not df.empty else "0.000",
    )
    cols[3].metric("CSV rows", len(df))

    st.dataframe(df, use_container_width=True, hide_index=True)

    if config.dataset_csv_path.exists():
        st.download_button(
            "Download dataset CSV",
            data=config.dataset_csv_path.read_bytes(),
            file_name="dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )


def render_test_tab(
    config: PipelineConfig,
    manager: DatasetManager,
    dictionary: DictionaryManager,
) -> None:
    st.subheader("Test Regional Speech")
    speech_category = select_speech_category(
        "Test speech category",
        "test_speech_category",
        speech_categories(manager, dictionary),
        include_all=True,
    )

    test_audio_dir = config.data_dir / "test_audio"
    recorder = AudioRecorder(test_audio_dir, sample_rate=config.sample_rate)

    left, right = st.columns([0.36, 0.64], gap="large")

    with left:
        st.caption("Record or upload a regional speech sample to predict from your verified dataset.")
        seconds = st.number_input(
            "Test record seconds",
            min_value=1.0,
            max_value=120.0,
            value=5.0,
            step=1.0,
        )
        if st.button("Record test speech", type="primary", use_container_width=True):
            reset_test_sample()
            with st.spinner("Recording test speech..."):
                audio_path = recorder.record(seconds, file_id=f"test-{uuid.uuid4()}")
            st.session_state.test_audio_path = str(audio_path)
            st.success("Test speech recorded.")

        upload = st.file_uploader(
            "Upload test audio",
            type=["wav", "flac", "ogg", "mp3", "m4a"],
            key="test_audio_upload",
        )
        if upload and st.button("Import test audio", use_container_width=True):
            reset_test_sample()
            upload_dir = config.data_dir / "test_uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            upload_path = upload_dir / upload.name
            upload_path.write_bytes(upload.getbuffer())
            audio_path = recorder.import_audio(upload_path, file_id=f"test-{uuid.uuid4()}")
            st.session_state.test_audio_path = str(audio_path)
            st.success("Test audio imported.")

        if st.session_state.get("test_audio_path"):
            st.audio(st.session_state.test_audio_path)
            st.caption(st.session_state.test_audio_path)

    with right:
        records = manager.list_records()
        filtered_records = [
            record
            for record in records
            if record.verified
            and (
                speech_category == "All"
                or record.speech_category.lower() == speech_category.lower()
            )
        ]
        verified_count = len(filtered_records)
        st.metric("Verified samples available", verified_count)

        can_predict = bool(st.session_state.get("test_audio_path") and verified_count)
        if st.button("Predict Bangla and English", disabled=not can_predict, use_container_width=True):
            try:
                engine = DatasetPredictionEngine(
                    records,
                    speech_category=None if speech_category == "All" else speech_category,
                )
                with st.spinner("Comparing test speech with dataset audio..."):
                    prediction = engine.predict_from_audio(Path(st.session_state.test_audio_path))
            except Exception as exc:
                st.error(str(exc))
            else:
                st.session_state.prediction_bn_text = prediction.bn_text
                st.session_state.prediction_en_text = prediction.en_text
                st.session_state.prediction_ctg_text = prediction.ctg_text
                st.session_state.prediction_confidence = prediction.confidence
                st.session_state.prediction_matches = [
                    {
                        "similarity": match.similarity,
                        "id": match.record.id,
                        "speech_category": match.record.speech_category,
                        "ctg_text": match.record.ctg_text,
                        "bn_text": match.record.bn_text,
                        "en_text": match.record.en_text,
                        "audio_path": match.record.audio_path,
                    }
                    for match in prediction.matches
                ]
                st.success("Prediction complete.")

        st.text_area(
            "Predicted Bangla",
            value=st.session_state.get("prediction_bn_text", ""),
            height=90,
            disabled=True,
        )
        st.text_area(
            "Predicted English",
            value=st.session_state.get("prediction_en_text", ""),
            height=90,
            disabled=True,
        )
        st.text_area(
            "Closest regional speech text",
            value=st.session_state.get("prediction_ctg_text", ""),
            height=90,
            disabled=True,
        )
        st.metric(
            "Prediction confidence",
            f"{float(st.session_state.get('prediction_confidence', 0.0)):.3f}",
        )

    matches = st.session_state.get("prediction_matches", [])
    if matches:
        st.divider()
        st.subheader("Closest Dataset Matches")
        st.dataframe(pd.DataFrame(matches), use_container_width=True, hide_index=True)

    st.info(
        "This test mode uses nearest matches from your verified dataset. "
        "It becomes useful after you collect repeated words and phrases from multiple speakers."
    )


def render_export_tab(config: PipelineConfig, manager: DatasetManager) -> None:
    output_dir = st.text_input(
        "Hugging Face export folder",
        value=str(ROOT / "exports" / "hf_dataset"),
    )
    manifest_path = st.text_input(
        "Training manifest path",
        value=str(ROOT / "data" / "train_manifest.jsonl"),
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Export Hugging Face dataset", use_container_width=True):
            try:
                metadata_path = manager.export_huggingface_format(Path(output_dir))
            except Exception as exc:
                st.error(str(exc))
            else:
                st.success(f"Exported {metadata_path}")

    with col_b:
        if st.button("Create CTG training manifest", use_container_width=True):
            try:
                records = manager.list_records()
                target = Path(manifest_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("w", encoding="utf-8") as handle:
                    for record in records:
                        if record.verified:
                            item = {
                                "audio_filepath": record.audio_path,
                                "speech_category": record.speech_category,
                                "text": record.ctg_text,
                                "record_id": record.id,
                                "confidence": record.confidence,
                            }
                            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            except Exception as exc:
                st.error(str(exc))
            else:
                st.success(f"Created {manifest_path}")


def render_dictionary_tab(
    config: PipelineConfig,
    manager: DatasetManager,
    dictionary: DictionaryManager,
) -> None:
    st.subheader("Regional Speech Dictionary")
    speech_category = select_speech_category(
        "Dictionary speech category",
        "dictionary_speech_category",
        speech_categories(manager, dictionary),
    )

    with st.form("dictionary_entry_form", clear_on_submit=True):
        col_a, col_b, col_c = st.columns(3)
        ctg_term = col_a.text_input(f"{speech_category} word or phrase")
        bn_meaning = col_b.text_input("Bangla meaning")
        en_meaning = col_c.text_input("English meaning")

        col_d, col_e = st.columns(2)
        pronunciation = col_d.text_input("Pronunciation")
        part_of_speech = col_e.selectbox(
            "Part of speech",
            ["", "noun", "verb", "adjective", "adverb", "phrase", "expression", "other"],
        )

        example_ctg = st.text_area("Example regional speech sentence", height=80)
        example_bn = st.text_area("Example Bangla translation", height=80)
        example_en = st.text_area("Example English translation", height=80)
        notes = st.text_area("Notes", height=80)

        submitted = st.form_submit_button("Save dictionary entry", type="primary")
        if submitted:
            if not ctg_term.strip():
                st.error("Regional speech term is required.")
            else:
                entry = dictionary.add_entry(
                    ctg_term=ctg_term,
                    speech_category=speech_category,
                    bn_meaning=bn_meaning,
                    en_meaning=en_meaning,
                    pronunciation=pronunciation,
                    part_of_speech=part_of_speech,
                    example_ctg=example_ctg,
                    example_bn=example_bn,
                    example_en=example_en,
                    notes=notes,
                )
                st.success(f"Saved dictionary entry {entry.ctg_term}.")

    st.divider()
    query = st.text_input("Search dictionary")
    entries = dictionary.search(query, speech_category=speech_category)
    df = pd.DataFrame([entry.model_dump(mode="json") for entry in entries])
    if df.empty:
        st.info("No dictionary entries yet.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)

    if config.dictionary_csv_path.exists():
        st.download_button(
            "Download dictionary CSV",
            data=config.dictionary_csv_path.read_bytes(),
            file_name="dictionary.csv",
            mime="text/csv",
            use_container_width=True,
        )


def main() -> None:
    config = get_config()
    config.ensure_dirs()
    manager = get_manager(config)
    dictionary = get_dictionary_manager(config)

    st.title("Regional Speech Dataset")
    render_sidebar(config, manager)

    collect_tab, dictionary_tab, test_tab, dataset_tab, export_tab = st.tabs(
        ["Collect", "Dictionary", "Test", "Dataset", "Export"]
    )
    with collect_tab:
        render_collect_tab(config, manager, dictionary)
    with dictionary_tab:
        render_dictionary_tab(config, manager, dictionary)
    with test_tab:
        render_test_tab(config, manager, dictionary)
    with dataset_tab:
        render_dataset_tab(config, manager, dictionary)
    with export_tab:
        render_export_tab(config, manager)


if __name__ == "__main__":
    main()
