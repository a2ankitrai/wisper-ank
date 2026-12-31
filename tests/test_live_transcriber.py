"""Tests for transcribing long recordings in parts while they are being made."""

import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from whisper_dictation.config import DictationConfig
from whisper_dictation.dictation_app import DictationApp
from whisper_dictation.live_transcriber import LiveTranscriber
from whisper_dictation.transcriber import Transcriber

RATE = LiveTranscriber.SAMPLE_RATE


def recording(seconds, pauses=()):
    """Every sample is unique, so lost or repeated audio shows; pauses are 0."""
    audio = np.arange(1, seconds * RATE + 1, dtype=np.float32)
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


class FakeTranscriber:
    supports_live = True

    def __init__(self):
        self.parts = []

    def transcribe(self, audio):
        self.parts.append(audio)
        return f"part{len(self.parts)}"


@pytest.fixture(autouse=True)
def fake_speech_detector():
    with patch("faster_whisper.vad.get_speech_timestamps", side_effect=find_speech):
        yield


def run(audio, transcriber=None, step=1.0):
    """Feed a recording in steps, as if it was spoken; no waiting."""
    transcriber = transcriber or FakeTranscriber()
    chunks = []
    with patch.object(LiveTranscriber, "_run"):
        live = LiveTranscriber(transcriber, chunks)
    size = int(step * RATE)
    for i in range(0, len(audio), size):
        chunks.append(audio[i:i + size].reshape(-1, 1))
        live._transcribe_next_part()
    return live, transcriber


class TestParts:
    @pytest.mark.parametrize("step", [0.3, 1.0, 7.0])
    def test_every_sample_is_transcribed_exactly_once(self, step):
        audio = recording(95, pauses=[(10, 11), (24, 25), (30, 31), (52, 53.5), (80, 81)])
        live, transcriber = run(audio, step=step)
        text = live.finish(audio)
        assert len(transcriber.parts) == 4
        assert np.array_equal(np.concatenate(transcriber.parts), audio)
        assert text == "part1 part2 part3 part4"

    def test_cuts_only_inside_pauses(self):
        audio = recording(60, pauses=[(24, 25), (50, 51)])
        live, transcriber = run(audio)
        live.finish(audio)
        ends = np.cumsum([len(p) for p in transcriber.parts])[:-1] / RATE
        assert ends == pytest.approx([24.35, 50.35], abs=0.01)

    def test_short_recordings_are_left_alone(self):
        audio = recording(20, pauses=[(9, 11)])
        live, transcriber = run(audio)
        assert live.finish(audio) is None
        assert transcriber.parts == []

    def test_gaps_between_words_are_not_pauses(self):
        audio = recording(60, pauses=[(t, t + 0.5) for t in range(1, 60, 2)])
        live, _ = run(audio)
        assert live.finish(audio) is None

    @pytest.mark.parametrize("pause", [1, 3, 6, 15, 40])
    def test_long_pauses_are_used_too(self, pause):
        """A pause of over 3 seconds used to be missed."""
        audio = recording(200, pauses=[(t, t + pause) for t in (22, 80, 140)])
        live, transcriber = run(audio)
        live.finish(audio)
        assert len(transcriber.parts) >= 4
        assert np.array_equal(np.concatenate(transcriber.parts), audio)

    def test_silence_at_the_start_is_fine(self):
        transcriber = FakeTranscriber()
        real = transcriber.transcribe
        transcriber.transcribe = lambda a: real(a) if a.any() else ""
        audio = recording(100, pauses=[(0, 45), (70, 71)])
        live, _ = run(audio, transcriber)
        assert not live.failed
        assert live.finish(audio) is not None
        assert np.concatenate(transcriber.parts)[-1] == audio[-1]

    def test_a_short_last_part_is_done_with_the_one_before(self):
        audio = recording(52, pauses=[(24, 25), (49, 50)])
        live, transcriber = run(audio)
        assert len(live.texts) == 2
        text = live.finish(audio)
        first, second, last = transcriber.parts
        assert np.array_equal(np.concatenate([first, last]), audio)
        assert text == "part1 part3"

    def test_one_word_after_a_long_pause_is_not_done_alone(self):
        audio = recording(59, pauses=[(24, 25), (49, 58)])
        live, transcriber = run(audio)
        assert len(live.texts) == 2
        assert live.finish(audio) == "part1 part3"
        assert np.array_equal(np.concatenate([transcriber.parts[0], transcriber.parts[2]]), audio)

    def test_only_new_audio_is_searched(self):
        """Without a pause, searching everything each second gets ever slower."""
        with patch("faster_whisper.vad.get_speech_timestamps", return_value=[]) as search:
            run(recording(300))
        assert max(len(c.args[0]) for c in search.call_args_list) <= 5 * RATE


class TestFallsBackToTheWholeRecording:
    AUDIO = recording(40, pauses=[(24, 25)])

    def _start(self, transcriber):
        with patch.object(LiveTranscriber, "CHECK_EVERY", 0.01):
            live = LiveTranscriber(transcriber, [self.AUDIO.reshape(-1, 1)])
            deadline = time.monotonic() + 3
            while not (live.texts or live.failed) and time.monotonic() < deadline:
                time.sleep(0.01)
        return live

    def test_works_in_the_background(self):
        live = self._start(FakeTranscriber())
        assert live.finish(self.AUDIO) == "part1 part2"
        assert not live._thread.is_alive()

    def test_when_a_part_fails(self):
        transcriber = MagicMock(supports_live=True)
        transcriber.transcribe.side_effect = RuntimeError("GPU error")
        assert self._start(transcriber).finish(self.AUDIO) is None

    def test_when_a_part_is_empty(self):
        transcriber = MagicMock(supports_live=True)
        transcriber.transcribe.return_value = ""
        assert self._start(transcriber).finish(self.AUDIO) is None

    def test_when_the_last_part_fails(self):
        transcriber = MagicMock(supports_live=True)
        transcriber.transcribe.side_effect = ["part1", RuntimeError("GPU error")]
        assert self._start(transcriber).finish(self.AUDIO) is None

    def test_when_a_part_hangs(self):
        import threading

        release = threading.Event()
        transcriber = MagicMock(supports_live=True)
        transcriber.transcribe.side_effect = lambda _audio: release.wait(5)
        with patch.object(LiveTranscriber, "CHECK_EVERY", 0.01), \
             patch.object(LiveTranscriber, "FINISH_TIMEOUT", 0.1):
            live = LiveTranscriber(transcriber, [self.AUDIO.reshape(-1, 1)])
            time.sleep(0.1)
            assert live.finish(self.AUDIO) is None
        release.set()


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


def test_the_last_part_may_not_silently_come_back_empty():
    transcriber = FakeTranscriber()
    audio = recording(40, pauses=[(24, 25)])
    live, _ = run(audio, transcriber)
    transcriber.transcribe = lambda _audio: ""
    assert live.finish(audio) is None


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
