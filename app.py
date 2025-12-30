"""Simple speech-to-text web app with optional diarization.

Run with `python app.py` and open the printed Gradio URL.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import gradio as gr
from faster_whisper import WhisperModel

try:  # Optional dependency; only needed when diarization is enabled.
    from pyannote.audio import Pipeline
except Exception:  # pragma: no cover - optional import fallback
    Pipeline = None

MODEL_CACHE: Dict[str, WhisperModel] = {}
DEFAULT_MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")
DEFAULT_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")


def format_time(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def load_model(model_size: str = DEFAULT_MODEL_SIZE) -> WhisperModel:
    if model_size not in MODEL_CACHE:
        MODEL_CACHE[model_size] = WhisperModel(
            model_size_or_path=model_size,
            device="auto",
            compute_type=DEFAULT_COMPUTE_TYPE,
        )
    return MODEL_CACHE[model_size]


def diarize_audio(audio_path: str, hf_token: str, progress: gr.Progress) -> List[Dict]:
    if Pipeline is None:
        raise gr.Error(
            "pyannote.audio is not installed. Install it or disable diarization."
        )
    if not hf_token:
        raise gr.Error("Hugging Face token is required for diarization.")

    progress(0.55, desc="Running diarization")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=hf_token)
    diarization = pipeline(audio_path)

    speaker_turns: List[Dict] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        speaker_turns.append(
            {
                "speaker": speaker,
                "start": float(turn.start),
                "end": float(turn.end),
            }
        )
    return speaker_turns


def pick_speaker(start: float, end: float, speaker_turns: List[Dict]) -> str:
    best_speaker = "Speaker ?"
    best_overlap = 0.0
    for turn in speaker_turns:
        overlap_start = max(start, turn["start"])
        overlap_end = min(end, turn["end"])
        overlap = max(0.0, overlap_end - overlap_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = turn["speaker"]
    return best_speaker


def transcribe_audio(
    audio_path: str,
    language: str,
    diarize: bool,
    hf_token: Optional[str],
    progress: gr.Progress,
):
    progress(0.1, desc="Loading model")
    model = load_model()

    progress(0.2, desc="Transcribing audio")
    segments, info = model.transcribe(
        audio_path,
        language=None if language == "Auto" else language,
        beam_size=5,
        word_timestamps=False,
    )

    transcript_segments = []
    for segment in segments:
        transcript_segments.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip(),
            }
        )

    speaker_turns: List[Dict] = []
    if diarize:
        speaker_turns = diarize_audio(audio_path, hf_token or "", progress)

    progress(0.8, desc="Formatting transcript")
    formatted = []
    for seg in transcript_segments:
        speaker = pick_speaker(seg["start"], seg["end"], speaker_turns) if speaker_turns else "Speaker"
        formatted.append(
            {
                "Speaker": speaker,
                "Start": format_time(seg["start"]),
                "End": format_time(seg["end"]),
                "Text": seg["text"],
            }
        )

    transcript_lines = [
        f"[{row['Start']} - {row['End']}] {row['Speaker']}: {row['Text']}"
        for row in formatted
    ]
    transcript_text = "\n".join(transcript_lines)

    progress(1.0, desc="Done")
    return formatted, transcript_text


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Speech-to-Text (English & Ukrainian)") as demo:
        gr.Markdown(
            """
            ## 🎙️ Speech-to-Text
            - Upload an MP3, WAV, or M4A file.
            - Get timestamps, transcript, and optional speaker labels.
            - Supports English and Ukrainian.
            - All processing runs locally using open-source models.
            """
        )

        with gr.Row():
            audio_file = gr.File(
                label="Audio file (MP3, WAV, M4A)",
                file_types=["audio"],
                type="filepath",
            )
            language = gr.Dropdown(
                ["Auto", "English", "Ukrainian"],
                value="Auto",
                label="Transcription language",
            )

        with gr.Row():
            diarize = gr.Checkbox(label="Enable speaker diarization")
            hf_token = gr.Textbox(
                label="Hugging Face token (required for diarization)",
                type="password",
                placeholder="hf_xxx",
            )

        submit_btn = gr.Button("Transcribe")
        with gr.Tab("Transcript"):
            transcript_text = gr.Textbox(label="Transcript", lines=10)
        with gr.Tab("Segments"):
            transcript_table = gr.DataFrame(headers=["Speaker", "Start", "End", "Text"], datatype=["str", "str", "str", "str"])

        submit_btn.click(
            fn=lambda file, lang, dia, token, progress=gr.Progress(track_tqdm=True): transcribe_audio(
                file, lang, dia, token, progress
            ),
            inputs=[audio_file, language, diarize, hf_token],
            outputs=[transcript_table, transcript_text],
        )

    return demo


if __name__ == "__main__":
    interface = build_interface()
    interface.launch()
