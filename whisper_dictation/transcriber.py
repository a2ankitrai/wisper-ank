"""Transcription with Whisper: on the GPU if possible, else with Faster-Whisper."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from . import gpu_model


class Transcriber:
    """Transcribes audio using Faster-Whisper with support for translation and multilingual."""

    def __init__(
        self,
        model_size: str = "base",
        language: str | None = "en",
        translate: bool = False,
        multilingual: bool = False,
        hotwords: list[str] | None = None,
        load: bool = True,
    ):
        self.model_size = model_size
        self.model = None
        self.on_gpu = False
        self.language = language
        self.translate = translate
        self.multilingual = multilingual
        self.hotwords = hotwords or []
        self._load_lock = threading.Lock()
        self._on_disk = False  # the CPU model was loaded before
        if load:
            self.load()

    def load(self) -> None:
        """Load (downloading on first use) the Whisper model; idempotent.

        Raises on failure (e.g. no internet for a first download), leaving
        the transcriber unloaded so a later call can retry.
        """
        with self._load_lock:
            if self.model is not None:
                return
            # Switching language mid-recording needs faster-whisper;
            # whisper.cpp picks one language for the whole recording.
            if not self.multilingual and gpu_model.gpu_available():
                print(f"⏳ Loading Whisper model '{self.model_size}' on the GPU...")
                try:
                    self.model = gpu_model.GpuWhisperModel(self.model_size)
                    self.on_gpu = True
                    print("✅ Model loaded!")
                    return
                except Exception as e:
                    print(f"⚠️  Can't use the GPU, using the CPU instead: {e}", file=sys.stderr)
            print(f"⏳ Loading Faster-Whisper model '{self.model_size}'...")
            # Going online for a newer version is fine once, but not each time the
            # model comes back after an idle release, while the user is waiting.
            on_disk, self._on_disk = self._on_disk, False  # if this fails, go online next time
            self.model = WhisperModel(
                self.model_size, device="cpu", compute_type="int8", local_files_only=on_disk
            )
            self._on_disk = True
            print("✅ Model loaded!")

    def unload(self) -> None:
        """Free the model's memory; it loads again on the next use."""
        if not self._load_lock.acquire(blocking=False):
            return  # being loaded, so about to be used
        try:
            self.model = None
            self.on_gpu = False
        finally:
            self._load_lock.release()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def supports_live(self) -> bool:
        """Whether a recording can be transcribed in parts (see LiveTranscriber).

        Only where this was measured to be as accurate as doing it in one go.
        Without hotwords it made about 10% more mistakes: they are part of
        Whisper's prompt, which keeps the style of all parts the same.
        """
        return (
            self.loaded
            and self.on_gpu
            and self.language == "en"
            and not self.translate
            and bool(self.hotwords)
        )

    def transcribe(self, audio: Path | np.ndarray) -> str:
        """Transcribe an audio file, or 16 kHz samples, to text."""
        return " ".join(s.text.strip() for s in self.transcribe_segments(audio)).strip()

    def transcribe_segments(self, audio: Path | np.ndarray) -> list:
        """Like transcribe(), but in the pieces that Whisper returns.

        On the GPU they have a `pause_after`, see GpuWhisperModel.
        """
        self.load()
        # faster-whisper takes the hotwords as one string.
        hotwords = self.hotwords or None
        if hotwords and not self.on_gpu:
            hotwords = " ".join(hotwords)

        # Determine task
        task = "translate" if self.translate else "transcribe"

        # For multilingual mode, don't specify language (let Whisper detect)
        lang = None if self.multilingual else self.language

        segments, info = self.model.transcribe(
            audio if isinstance(audio, np.ndarray) else str(audio),
            language=lang,
            task=task,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            multilingual=self.multilingual,
            hotwords=hotwords,
        )

        return list(segments)
