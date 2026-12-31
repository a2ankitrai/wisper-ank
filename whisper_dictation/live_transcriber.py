"""Transcribes a long recording in parts while the user is still speaking.

Without it, all the work starts when the recording stops, so the wait grows
with its length. With it, only the last part is left to do by then.

People also pause in the middle of a sentence, and Whisper ends a sentence
wherever its audio ends ("the time is being. Spent on"). So the recording is
never simply cut at a pause: Whisper gets to hear what comes after it, and only
the text up to a sentence that ended before the last few seconds is kept. As
Whisper's times are not exact, each cut is checked before it is used.

Short recordings are not touched, and after any problem finish() returns None,
so that the caller transcribes the whole recording as usual. Nothing that was
said depends on this working.
"""

from __future__ import annotations

import re
import sys
import threading

import numpy as np


class LiveTranscriber:
    SAMPLE_RATE = 16000

    #: Seconds of new audio before trying to finish a part. Whisper looks at 30
    #: seconds at a time, so with much less it knows too little of the context.
    MIN_PART = 25.0

    #: Seconds of speech that must follow the end of a part. It shows whether
    #: the sentence really ended, and leaves enough for the last part: with only
    #: a word or two to go on, Whisper may make something up.
    MIN_AFTER = 5.0

    #: Cuts to check before waiting for more audio; each check takes about 1 s.
    MAX_CHECKS = 3

    #: How often to look for new audio.
    CHECK_EVERY = 1.0

    #: Longest wait for a part that is still being transcribed on finish().
    FINISH_TIMEOUT = 30.0

    def __init__(self, transcriber, chunks: list[np.ndarray]):
        """`chunks` is the list that the recorder is appending audio to."""
        self.transcriber = transcriber
        self.chunks = chunks
        self.texts: list[str] = []
        self.done = 0  # samples already transcribed
        self.failed = False
        self._next_try = int(self.MIN_PART * self.SAMPLE_RATE)  # recording length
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
        if length < self._next_try:
            return
        audio = self._samples(chunks, self.done, length)
        segments = self.transcriber.transcribe_segments(audio)
        count = self._finished(segments, audio)
        if count:
            self.texts.append(" ".join(s.text.strip() for s in segments[:count]))
            self.done += segments[count - 1].pause_after
            self._next_try = max(
                self.done + int(self.MIN_PART * self.SAMPLE_RATE),
                length + int(self.MIN_AFTER * self.SAMPLE_RATE),
            )
        else:
            # Wait longer each time: all of this audio is transcribed again.
            self._next_try = length + max(int(self.MIN_AFTER * self.SAMPLE_RATE), len(audio) // 3)

    def _finished(self, segments: list, audio: np.ndarray) -> int:
        """How many segments, from the first, are finished and safe to cut after."""
        checks = 0
        for count in range(len(segments) - 1, 0, -1):
            segment = segments[count - 1]
            text = segment.text.strip()
            if (
                segment.pause_after is None
                or not text.endswith((".", "?", "!"))
                or text.endswith("..")  # "...": hesitating, not finished
                or self._speech_seconds(audio[segment.pause_after:]) < self.MIN_AFTER
            ):
                continue
            if checks == self.MAX_CHECKS or self._stop.is_set():
                return 0
            checks += 1
            # With a word too many or too few after the cut, these differ.
            after = self.transcriber.transcribe(audio[segment.pause_after:])
            expected = " ".join(s.text for s in segments[count:])
            if self._first_words(after) == self._first_words(expected):
                return count
        return 0

    @staticmethod
    def _first_words(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())[:3]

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

    def _speech_seconds(self, audio: np.ndarray) -> float:
        from faster_whisper.vad import get_speech_timestamps

        speech = get_speech_timestamps(audio, min_silence_duration_ms=500, speech_pad_ms=0)
        return sum(s["end"] - s["start"] for s in speech) / self.SAMPLE_RATE

    def cancel(self) -> None:
        """Stop looking for parts to transcribe."""
        self._stop.set()

    def finish(self, audio: np.ndarray) -> str | None:
        """Text of the whole recording, or None if it must be done from scratch."""
        self.cancel()
        self._thread.join(self.FINISH_TIMEOUT)
        if self._thread.is_alive() or self.failed or not self.texts:
            return None
        try:
            last = self.transcriber.transcribe(audio[self.done:])
        except Exception as e:
            print(f"⚠️  Last part failed, transcribing everything again: {e}", file=sys.stderr)
            return None
        if not last:  # there is speech in it, see MIN_AFTER
            return None
        return " ".join([*self.texts, last])
