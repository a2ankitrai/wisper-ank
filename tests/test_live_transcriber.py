"""Tests for transcribing long recordings in parts while they are being made."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from whisper_dictation.config import DictationConfig
from whisper_dictation.dictation_app import DictationApp
from whisper_dictation.live_transcriber import LiveTranscriber
from whisper_dictation.transcriber import Transcriber

RATE = LiveTranscriber.SAMPLE_RATE


def recording(seconds, pauses=()):
    """Second n is the word "wn"; pauses are 0 (and their words are not said)."""
    audio = np.repeat(np.arange(1, seconds + 1, dtype=np.float32), RATE)
    for start, end in pauses:
        audio[int(start * RATE):int(end * RATE)] = 0
    return audio


def find_speech(audio, min_silence_duration_ms=500, **_):
    """Stand-in for the speech detector: everything that isn't 0."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (audio != 0).astype(int), [0]])))
    speech = [{"start": int(s), "end": int(e)} for s, e in zip(edges[::2], edges[1::2])]
    merged = speech[:1]
    for part in speech[1:]:
        if part["start"] - merged[-1]["end"] < min_silence_duration_ms * RATE / 1000:
            merged[-1]["end"] = part["end"]
        else:
            merged.append(part)
    return merged


class FakeWhisper:
    """Ends a sentence where one ends, but also wherever its audio ends.

    `ends` are the seconds where a sentence really ends.
    """

    supports_live = True

    def __init__(self, ends=()):
        self.ends = ends
        self.calls = 0
        self.pause_error = 0  # seconds that pause_after is wrong

    def transcribe_segments(self, audio):
        self.calls += 1
        segments, words = [], []
        values = [int(v) for v in dict.fromkeys(audio.tolist()) if v]
        for n in values:
            words.append(f"w{n}")
            if n in self.ends or n == values[-1]:
                last = int(np.flatnonzero(audio == n)[-1])
                pause = last + RATE // 2
                quiet = pause < len(audio) and audio[pause] == 0
                segments.append(SimpleNamespace(
                    text=" " + " ".join(words) + ".",
                    pause_after=pause + self.pause_error * RATE if quiet else None,
                ))
                words = []
        return segments

    def transcribe(self, audio):
        return " ".join(s.text.strip() for s in self.transcribe_segments(audio))


@pytest.fixture(autouse=True)
def fake_speech_detector():
    with patch("faster_whisper.vad.get_speech_timestamps", side_effect=find_speech):
        yield


def run(audio, whisper, step=1.0):
    """Feed a recording in steps, as if it was spoken; no waiting."""
    chunks = []
    with patch.object(LiveTranscriber, "_run"):
        live = LiveTranscriber(whisper, chunks)
    size = int(step * RATE)
    for i in range(0, len(audio), size):
        chunks.append(audio[i:i + size].reshape(-1, 1))
        live._transcribe_next_part()
    return live


class TestParts:
    PAUSES = [(10, 11), (24, 25), (30, 31), (52, 54), (80, 81), (100, 101)]

    @pytest.mark.parametrize("step", [0.3, 1.0, 7.0])
    def test_same_text_as_in_one_go(self, step):
        audio = recording(115, self.PAUSES)
        whisper = FakeWhisper(ends=[10, 24, 30, 52, 80, 100])
        live = run(audio, whisper, step)
        assert len(live.texts) >= 3
        assert live.finish(audio) == whisper.transcribe(audio)

    def test_a_pause_in_a_sentence_does_not_end_it(self):
        """It became "the time is being. Spent on", which had to be corrected."""
        audio = recording(115, self.PAUSES)
        whisper = FakeWhisper(ends=[10, 52])  # the other pauses: thinking
        live = run(audio, whisper)
        assert live.texts
        assert live.finish(audio) == whisper.transcribe(audio)

    @pytest.mark.parametrize("error", [-3, 3])
    def test_a_cut_in_the_wrong_place_is_not_used(self, error):
        """Whisper's times can be off, which would lose or repeat words."""
        audio = recording(60, [(10, 11), (24, 25)])
        whisper = FakeWhisper(ends=[10, 24])
        whisper.pause_error = error
        live = run(audio, whisper)
        assert live.texts == []
        assert live.finish(audio) is None

    def test_a_hesitation_is_not_an_end(self):
        audio = recording(40, [(10, 11)])
        whisper = FakeWhisper(ends=[10])
        real = whisper.transcribe_segments

        def hesitating(audio):
            segments = real(audio)
            segments[0].text = segments[0].text.replace(".", "...")
            return segments

        whisper.transcribe_segments = hesitating
        assert run(audio, whisper).texts == []

    def test_short_recordings_are_left_alone(self):
        audio = recording(24, [(9, 11)])
        whisper = FakeWhisper(ends=[9])
        live = run(audio, whisper)
        assert live.finish(audio) is None
        assert whisper.calls == 0

    def test_a_part_ends_only_with_enough_speech_after_it(self):
        """One last word, transcribed on its own, invites made-up text."""
        audio = recording(40, [(20, 37)])
        assert run(audio, FakeWhisper(ends=[20])).texts == []

    def test_silence_at_the_start_is_fine(self):
        audio = recording(120, [(0, 45), (70, 71)])
        whisper = FakeWhisper(ends=[70])
        live = run(audio, whisper)
        assert live.texts
        assert live.finish(audio) == whisper.transcribe(audio)

    def test_without_sentence_ends_it_tries_less_and_less(self):
        """Each try transcribes everything since the last part again."""
        whisper = FakeWhisper()
        run(recording(600), whisper)
        assert whisper.calls <= 13

    def test_stopping_does_not_wait_for_checks(self):
        audio = recording(40, [(10, 11)])
        whisper = FakeWhisper(ends=[10])
        with patch.object(LiveTranscriber, "_run"):
            live = LiveTranscriber(whisper, [audio.reshape(-1, 1)])
        live.cancel()
        live._transcribe_next_part()
        assert whisper.calls == 1


class TestFallsBackToTheWholeRecording:
    AUDIO = recording(40, [(24, 25)])

    def _start(self, whisper):
        with patch.object(LiveTranscriber, "CHECK_EVERY", 0.01):
            live = LiveTranscriber(whisper, [self.AUDIO.reshape(-1, 1)])
            deadline = time.monotonic() + 3
            while not (live.texts or live.failed) and time.monotonic() < deadline:
                time.sleep(0.01)
        return live

    def test_works_in_the_background(self):
        whisper = FakeWhisper(ends=[24])
        live = self._start(whisper)
        assert live.finish(self.AUDIO) == whisper.transcribe(self.AUDIO)
        assert not live._thread.is_alive()

    def test_when_a_part_fails(self):
        whisper = MagicMock(supports_live=True)
        whisper.transcribe_segments.side_effect = RuntimeError("GPU error")
        assert self._start(whisper).finish(self.AUDIO) is None

    @pytest.mark.parametrize("result", [RuntimeError("GPU error"), [""]])
    def test_when_the_last_part_fails(self, result):
        live = self._start(FakeWhisper(ends=[24]))
        live._stop.set()
        live._thread.join(2)
        live.transcriber = MagicMock()
        live.transcriber.transcribe.side_effect = result
        assert live.finish(self.AUDIO) is None

    def test_when_a_part_hangs(self):
        import threading

        release = threading.Event()
        whisper = MagicMock(supports_live=True)
        whisper.transcribe_segments.side_effect = lambda _audio: release.wait(5) and []
        with patch.object(LiveTranscriber, "CHECK_EVERY", 0.01), \
             patch.object(LiveTranscriber, "FINISH_TIMEOUT", 0.1):
            live = LiveTranscriber(whisper, [self.AUDIO.reshape(-1, 1)])
            time.sleep(0.1)
            assert live.finish(self.AUDIO) is None
        release.set()


class TestPauseAfterASegment:
    """Whisper only gets the speech; the cut must be in the real recording."""

    #: 0-10 s, 13-20 s and 21-30 s; joined at 10 s and 17 s.
    SPEECH = [
        {"start": 0, "end": 10 * RATE},
        {"start": 13 * RATE, "end": 20 * RATE},
        {"start": 21 * RATE, "end": 30 * RATE},
    ]

    @pytest.mark.parametrize("end, pause", [
        (9.5, 11.5), (10.0, 11.5), (16.5, 20.5), (17.0, 20.5), (13.0, None), (26.0, None),
    ])
    def test_finds_the_closest(self, end, pause):
        from whisper_dictation.gpu_model import _pause_near

        found = _pause_near(int(end * RATE), self.SPEECH)
        assert found == (None if pause is None else int(pause * RATE))


class TestWhereItIsUsed:
    @pytest.mark.parametrize("change, expected", [
        ({}, True), ({"on_gpu": False}, False), ({"language": "nl"}, False),
        ({"language": None}, False), ({"translate": True}, False), ({"model": None}, False),
        ({"hotwords": []}, False),
    ])
    def test_only_where_it_was_measured(self, change, expected):
        transcriber = Transcriber("small", hotwords=["Zeplin"], load=False)
        transcriber.model, transcriber.on_gpu = MagicMock(), True
        for name, value in change.items():
            setattr(transcriber, name, value)
        assert transcriber.supports_live is expected


class TestInTheApp:
    @pytest.fixture
    def app(self):
        with patch("whisper_dictation.dictation_app.AudioFeedback"), \
             patch("whisper_dictation.dictation_app.TextTyper"), \
             patch("whisper_dictation.dictation_app.Transcriber"), \
             patch("whisper_dictation.dictation_app.AudioRecorder"):
            app = DictationApp(config=DictationConfig(remove_fillers=False))
        app.recorder.stop.return_value = np.zeros(RATE, dtype=np.float32)
        app.transcriber.transcribe.return_value = "all of it"
        yield app
        app.running = False

    def _dictate(self, app):
        import threading

        for command in ("start", "stop"):
            app.commands.put(command)
        threading.Thread(target=app._worker_loop, daemon=True).start()
        app.commands.join()
        app.wait_for_processing()

    def test_uses_the_live_text(self, app):
        with patch("whisper_dictation.dictation_app.LiveTranscriber") as live:
            live.return_value.finish.return_value = "live text"
            live.return_value.texts = ["live"]
            self._dictate(app)
        app.typer.type_text.assert_called_once_with("live text ")
        app.transcriber.transcribe.assert_not_called()

    def test_transcribes_everything_if_live_gives_up(self, app):
        with patch("whisper_dictation.dictation_app.LiveTranscriber") as live:
            live.return_value.finish.return_value = None
            self._dictate(app)
        app.typer.type_text.assert_called_once_with("all of it ")

    def test_too_short_recordings_leave_no_thread_behind(self, app):
        """One thread per accidental tap, for as long as the app runs."""
        app.recorder.stop.return_value = None
        started = []
        real = LiveTranscriber.__init__

        def record(live, *args):
            real(live, *args)
            started.append(live)

        with patch.object(LiveTranscriber, "__init__", record):
            self._dictate(app)
        started[0]._thread.join(2)
        assert not started[0]._thread.is_alive()

    def test_stops_when_the_microphone_fails(self, app):
        import threading

        app.recorder.reopen_if_silent.side_effect = RuntimeError("unplugged")
        with patch("whisper_dictation.dictation_app.LiveTranscriber") as live:
            for command in ("start", "check_microphone"):
                app.commands.put(command)
            threading.Thread(target=app._worker_loop, daemon=True).start()
            app.commands.join()
        live.return_value.cancel.assert_called_once()
        assert app.live is None


def test_one_model_is_never_used_by_two_threads_at_once():
    """whisper.cpp crashes on that; a new recording can overlap the last one."""
    import threading

    from whisper_dictation.gpu_model import GpuWhisperModel

    busy, overlaps = threading.Lock(), []

    def native(*_args, **_kwargs):
        overlaps.append(not busy.acquire(blocking=False))
        time.sleep(0.02)
        if not overlaps[-1]:
            busy.release()
        return []

    model = GpuWhisperModel.__new__(GpuWhisperModel)
    model._lock = threading.Lock()
    model._model = MagicMock()
    model._model.transcribe.side_effect = native
    threads = [threading.Thread(target=model.transcribe, args=(recording(2),)) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert overlaps == [False] * 5
