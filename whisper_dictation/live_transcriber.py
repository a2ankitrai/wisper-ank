"""Transcribes a long recording in parts while the user is still speaking.

Without it, all the work starts when the recording stops, so the wait grows
with its length. With it, only the last part is left to do by then.

The recording is only ever cut in the middle of a pause, once at least
MIN_PART seconds have been spoken. Shorter recordings are not touched, and
after any problem finish() returns None, so that the caller transcribes the
whole recording as usual. Nothing that was said depends on this working.
"""

from __future__ import annotations

import sys
import threading

import numpy as np


class LiveTranscriber:
    SAMPLE_RATE = 16000

    #: Seconds of audio in a part. Whisper looks at 30 seconds at a time, so
    #: much shorter parts would cost accuracy and do more work in total.
    MIN_PART = 20.0

    #: A silence this long is a pause between phrases, not a gap between words.
    MIN_PAUSE = 0.7

    #: A last part shorter than this is done together with the part before it:
    #: with only a word or two to go on, Whisper may make something up.
    MIN_LAST_PART = 5.0

    #: How often to look for a pause.
    CHECK_EVERY = 1.0

    #: Longest wait for a part that is still being transcribed on finish().
    FINISH_TIMEOUT = 30.0

    def __init__(self, transcriber, chunks: list[np.ndarray]):
        """`chunks` is the list that the recorder is appending audio to."""
        self.transcriber = transcriber
        self.chunks = chunks
        self.texts: list[str] = []
        self.starts: list[int] = []  # first sample of each part in texts
        self.done = 0  # samples already transcribed
        self.failed = False
        self._searched = 0  # samples already searched for a pause
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.wait(self.CHECK_EVERY):
                if self.transcriber.supports_live:
                    self._transcribe_next_part()
        except Exception as e:
            self.failed = True
            print(f"⚠️  Live transcription stopped: {e}", file=sys.stderr)

    def _transcribe_next_part(self) -> None:
        # The recorder only appends to the list, so a copy is always consistent.
        chunks = list(self.chunks)
        length = sum(len(c) for c in chunks)
        start = max(self.done + int(self.MIN_PART * self.SAMPLE_RATE), self._searched)
        if length < start + self.SAMPLE_RATE:
            return
        pause = self._find_pause(self._samples(chunks, start, length))
        if pause is None:
            # Next time, start a bit earlier: a pause may be only half recorded.
            self._searched = length - 3 * self.SAMPLE_RATE
            return
        cut = start + pause
        text = self.transcriber.transcribe(self._samples(chunks, self.done, cut))
        if text:
            self.texts.append(text)
            self.starts.append(self.done)
        elif self._has_speech(self._samples(chunks, self.done, cut)):
            raise RuntimeError("a part with speech came back empty")
        self.done = self._searched = cut

    @staticmethod
    def _samples(chunks: list[np.ndarray], start: int, end: int) -> np.ndarray:
        """Samples start..end of the recording.

        Joins only the chunks it needs: joining a long recording every second
        makes macOS hold on to over 1 GB of memory.
        """
        needed, position = [], 0
        for chunk in chunks:
            if position + len(chunk) > start and position < end:
                needed.append(chunk[max(0, start - position):end - position])
            position += len(chunk)
        return np.concatenate(needed, axis=0).flatten()

    def _find_pause(self, audio: np.ndarray) -> int | None:
        """A sample inside the first pause, even if it is still going on."""
        from faster_whisper.vad import get_speech_timestamps

        pause = int(self.MIN_PAUSE * self.SAMPLE_RATE)
        speech = get_speech_timestamps(
            audio, min_silence_duration_ms=int(self.MIN_PAUSE * 1000), speech_pad_ms=100
        )
        silence_from = 0
        for part in [*speech, {"start": len(audio), "end": len(audio)}]:
            if part["start"] - silence_from >= pause:
                return silence_from + pause // 2
            silence_from = part["end"]
        return None

    @staticmethod
    def _has_speech(audio: np.ndarray) -> bool:
        from faster_whisper.vad import get_speech_timestamps

        return bool(get_speech_timestamps(audio, min_silence_duration_ms=500))

    def cancel(self) -> None:
        """Stop looking for parts to transcribe."""
        self._stop.set()

    def finish(self, audio: np.ndarray) -> str | None:
        """Text of the whole recording, or None if it must be done from scratch."""
        self.cancel()
        self._thread.join(self.FINISH_TIMEOUT)
        if self._thread.is_alive() or self.failed or not self.texts:
            return None
        if len(audio) - self.done < self.MIN_LAST_PART * self.SAMPLE_RATE:
            self.done = self.starts.pop()
            self.texts.pop()
        try:
            rest = audio[self.done:]
            last = self.transcriber.transcribe(rest)
            if not last and self._has_speech(rest):
                return None
        except Exception as e:
            print(f"⚠️  Last part failed, transcribing everything again: {e}", file=sys.stderr)
            return None
        return " ".join(t for t in (*self.texts, last) if t)
