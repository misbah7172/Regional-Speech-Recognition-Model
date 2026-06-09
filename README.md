# Regional Speech Dataset Pipeline

Offline data collection and dataset building pipeline for regional speech such as Chatgaiya and Sylhet.

## Features

- Record microphone audio or import an existing audio file
- Label each sample with a speech category such as `Chatgaiya` or `Sylhet`
- Run local Whisper ASR with GPU and CPU fallback
- Collect verified regional speech, Bangla, and English labels from a human
- Validate dataset entries before storage
- Store records locally in append-only JSONL
- Maintain local category-specific dictionaries in CSV
- Export verified samples to a Hugging Face-style folder
- Keep audio and metadata ready for later ASR fine-tuning

## Project Structure

```text
Chatgaiya_Speech/
  README.md
  requirements.txt
  dashboard.py
  dataset_schema.json
  examples/
    collect_sample.py
    export_hf_dataset.py
  src/
    chatgaiya_speech/
      __init__.py
      audio_recorder.py
      asr_engine.py
      config.py
      dataset_manager.py
      models.py
      storage.py
      validation_engine.py
      training/
        __init__.py
        prepare_manifest.py
        train_whisper_skeleton.py
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Whisper must be available locally for fully offline execution. Download or cache the selected model before going offline.

Recorded WAV files are read directly without `ffmpeg`. For compressed imported audio such as MP3 or M4A, install `ffmpeg` or convert the file to WAV/FLAC first.

## Dashboard

```powershell
streamlit run dashboard.py
```

The dashboard supports microphone recording, audio upload, Whisper ASR, verified label entry, category-specific dictionary building, dataset-based speech testing, JSONL storage, automatic `data/dataset.csv` updates, dataset preview, CSV download, Hugging Face export, and training manifest creation.

Every saved sample updates both:

```text
data/dataset.jsonl
data/dataset.csv
```

The dictionary is stored beside the dataset:

```text
data/dictionary.csv
```

Use the Dictionary tab to add regional words or phrases with Bangla and English meanings. Each dictionary entry belongs to a speech category. While collecting a speech sample, the dashboard searches known dictionary terms from the selected category and shows matching meanings as a labeling helper.

Use the Test tab to record or upload regional speech and predict Bangla/English from the verified dataset. You can test against all categories or only one category, such as `Chatgaiya` or `Sylhet`. This starts as a nearest-match baseline, so it works best after collecting repeated words and phrases from multiple speakers.

## CLI Collection

Record from microphone:

```powershell
python examples/collect_sample.py --record-seconds 8
```

Record Sylhet speech:

```powershell
python examples/collect_sample.py --record-seconds 8 --speech-category Sylhet
```

Use an existing audio file:

```powershell
python examples/collect_sample.py --audio-path data\audio\sample.wav
```

The script will:

1. Create or copy the audio file into `data/audio`
2. Run Whisper ASR
3. Ask for verified CTG, Bangla, and English text
4. Validate the full record
5. Append it to `data/dataset.jsonl`
6. Sync `data/dataset.csv`

## Export Verified Dataset

```powershell
python examples/export_hf_dataset.py
```

Output:

```text
exports/hf_dataset/
  metadata.jsonl
  audio/
```

## Training Skeleton

Prepare a training manifest:

```powershell
python -m chatgaiya_speech.training.prepare_manifest --dataset data\dataset.jsonl --output data\train_manifest.jsonl
```

Start from `src/chatgaiya_speech/training/train_whisper_skeleton.py` for a future Whisper fine-tuning job.


## Notes

- This project does not include a chatbot interface.
- Translations are never auto-generated as final truth.
- User-provided labels are never overwritten.
- Records must pass validation before storage.
- Use `WHISPER_DEVICE=cpu` to force CPU mode.
