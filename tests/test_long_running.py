"""Regressions for problems that only show up after the app has run for a while."""

import os
import subprocess
import sys
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from whisper_dictation.audio_recorder import AudioRecorder
from whisper_dictation.config import DictationConfig
from whisper_dictation.dictation_app import DictationApp


def make_app(**config):
    with patch("whisper_dictation.dictation_app.AudioFeedback"), \
         patch("whisper_dictation.dictation_app.TextTyper"), \
         patch("whisper_dictation.dictation_app.Transcriber"), \
         patch("whisper_dictation.dictation_app.AudioRecorder"):
        return DictationApp(config=DictationConfig(**config))


class TestForgottenRecording:
    """A toggle recording left on used to grow for an hour, then block the queue."""

    def _recording_app(self, mode, age):
        app = make_app(recording_mode=mode)
        with app.lock:
            app._start_recording()
        app.commands.get_nowait()
        app.recording_started_at = time.monotonic() - age
        return app

    def test_toggle_recording_stops_at_the_limit(self):
        app = self._recording_app("toggle", DictationApp.MAX_TOGGLE_SECONDS + 1)
        app._check_recording_length()
        assert app.is_recording is False
        assert app.commands.get_nowait() == "stop_forgotten"

    def test_shorter_recording_continues(self):
        app = self._recording_app("toggle", DictationApp.MAX_TOGGLE_SECONDS - 30)
        app._check_recording_length()
        assert app.is_recording is True

    def test_held_push_to_talk_is_not_cut_off(self):
        app = self._recording_app("push_to_talk", DictationApp.MAX_TOGGLE_SECONDS + 1)
        app._check_recording_length()
        assert app.is_recording is True

    def test_text_is_kept_for_replay_but_not_typed(self):
        """The user has moved on: don't type minutes of speech into any window."""
        app = make_app()
        app.processors = []
        app.transcriber.transcribe.return_value = "hello"
        app.recorder.stop.return_value = np.zeros(16000, dtype=np.float32)
        app.commands.put("stop_forgotten")
        import threading

        worker = threading.Thread(target=app._worker_loop, daemon=True)
        worker.start()
        app.commands.join()
        app.wait_for_processing()
        app.running = False
        worker.join(2)

        app.typer.type_text.assert_not_called()
        assert list(app.history) == ["hello"]
        assert "to type it" in app.notice[0]


class TestMicrophoneRecovery:
    """PortAudio caches its device list; a stale one failed until a restart."""

    @patch("whisper_dictation.audio_recorder.sd")
    def test_refreshes_devices_and_retries(self, sd):
        good = MagicMock()
        sd.InputStream.side_effect = [RuntimeError("!obj"), good]
        recorder = AudioRecorder()
        recorder.start()
        assert recorder.stream is good
        assert recorder.recording is True
        sd._terminate.assert_called_once()
        sd._initialize.assert_called_once()

    @patch("whisper_dictation.audio_recorder.sd")
    def test_reports_the_error_if_the_retry_fails_too(self, sd):
        sd.InputStream.side_effect = RuntimeError("no microphone")
        recorder = AudioRecorder()
        with pytest.raises(RuntimeError, match="no microphone"):
            recorder.start()
        assert recorder.recording is False

    @patch("whisper_dictation.audio_recorder.sd")
    def test_does_not_reset_under_a_stream_that_is_still_closing(self, sd):
        import threading

        block = threading.Event()
        stuck = MagicMock()
        stuck.abort.side_effect = lambda: block.wait(10)
        recorder = AudioRecorder()
        try:
            recorder._close_stream(stuck, timeout=0.05)
            assert recorder._reset_portaudio() is False
            sd._terminate.assert_not_called()
        finally:
            block.set()


class TestSettingsSaveKeepsLoadedModels:
    """Editing the dictionary must not load a second copy of the same models."""

    def test_same_model_is_reused(self):
        with patch("whisper_dictation.transcriber.WhisperModel") as model_cls:
            app = make_app()
            from whisper_dictation.transcriber import Transcriber

            app.transcriber = Transcriber("base")
            loaded = app.transcriber.model
            app.apply_config(DictationConfig(dictionary={"foo": "Bar"}))
            assert model_cls.call_count == 1
            assert app.transcriber.model is loaded
            assert app.transcriber.hotwords == ["Bar"]

    def test_same_grammar_checker_is_reused(self):
        app = make_app(grammar_engine="gramformer")
        corrector = app.grammar_corrector
        corrector._model = "unavailable"
        with patch("whisper_dictation.dictation_app.Transcriber"):
            app.apply_config(
                DictationConfig(grammar_engine="gramformer", dictionary={"foo": "Bar"})
            )
        assert app.grammar_corrector is corrector
        assert corrector in app.processors


def test_recordings_left_by_a_killed_run_are_removed(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    ours = tmp_path / "wisperank-abc.wav"
    other = tmp_path / "tmpabc.wav"
    ours.touch()
    other.touch()
    make_app()._remove_stale_recordings()
    assert not ours.exists()
    assert other.exists()


class TestRestart:
    def test_new_app_does_not_inherit_the_launcher_marker(self, monkeypatch):
        """With it set, the launcher acts as a bare Python helper and exits."""
        from whisper_dictation import menu_bar_app

        monkeypatch.setenv("WISPERANK_STARTED", "1")
        with patch.object(menu_bar_app, "bundle_path", return_value="/X/WisperAnk.app"), \
             patch.object(menu_bar_app.subprocess, "Popen") as popen:
            menu_bar_app.MenuBarApp._restart(MagicMock(), None)
        assert "WISPERANK_STARTED" not in popen.call_args.kwargs["env"]
        assert popen.call_args.args[0][-2:] == ["/usr/bin/open", "/X/WisperAnk.app"]

    def test_waits_for_the_old_process_to_exit(self, tmp_path):
        from whisper_dictation.menu_bar_app import relaunch_command

        out = tmp_path / "out"
        old = subprocess.Popen(["sleep", "1"])
        new = subprocess.Popen(relaunch_command(old.pid, ["/usr/bin/touch", str(out)]))
        time.sleep(0.4)
        assert not out.exists()
        old.wait()
        assert new.wait(timeout=5) == 0
        assert out.exists()


class TestIdleModelRelease:
    """The speech and grammar models used to hold over 1 GB all day."""

    def _app(self, idle_for):
        app = make_app(grammar_engine="gramformer")
        app.model_status = "ready"
        app.grammar_corrector = MagicMock()
        app.models_used_at = time.monotonic() - idle_for
        return app

    def test_released_after_idle_time(self):
        app = self._app(DictationApp.MODEL_IDLE_SECONDS + 1)
        app._release_idle_models()
        app.transcriber.unload.assert_called_once()
        app.grammar_corrector.unload.assert_called_once()
        app._release_idle_models()  # only once, not on every poll
        app.transcriber.unload.assert_called_once()

    def test_kept_while_in_use(self):
        app = self._app(DictationApp.MODEL_IDLE_SECONDS - 30)
        app._release_idle_models()
        app.models_used_at = 0
        app.is_recording = True
        app._release_idle_models()
        app.is_recording = False
        app.pending = 1
        app._release_idle_models()
        app.transcriber.unload.assert_not_called()

    def test_reloaded_as_soon_as_the_next_recording_starts(self):
        app = self._app(DictationApp.MODEL_IDLE_SECONDS + 1)
        app._release_idle_models()
        with patch.object(app, "_load_model") as load:
            with app.lock:
                app._start_recording()
            deadline = time.monotonic() + 2
            while not load.called and time.monotonic() < deadline:
                time.sleep(0.01)
        load.assert_called_once()
        assert app.models_released is False

    def test_dictating_restarts_the_idle_time(self):
        app = self._app(DictationApp.MODEL_IDLE_SECONDS + 1)
        app.processors = []
        app.transcriber.transcribe.return_value = "hello"
        app._spawn_processing(np.zeros(16000, dtype=np.float32))
        app.wait_for_processing()
        app.running = False
        app._release_idle_models()
        app.transcriber.unload.assert_not_called()

    def test_saving_settings_while_released_does_not_load_models(self):
        with patch("whisper_dictation.transcriber.WhisperModel") as model_cls:
            app = make_app()
            from whisper_dictation.transcriber import Transcriber

            app.transcriber = Transcriber("base")
            app.model_status = "ready"
            app.models_used_at = time.monotonic() - DictationApp.MODEL_IDLE_SECONDS - 1
            app._release_idle_models()
            assert app.transcriber.model is None
            app.apply_config(DictationConfig(dictionary={"foo": "Bar"}))
            assert model_cls.call_count == 1
            assert app.models_released is True

    def test_transcriber_reloads_by_itself(self, tmp_path):
        from whisper_dictation.transcriber import Transcriber

        with patch("whisper_dictation.transcriber.WhisperModel") as model_cls:
            model_cls.return_value.transcribe.return_value = ([], None)
            transcriber = Transcriber("base")
            transcriber.unload()
            assert not transcriber.loaded
            transcriber.transcribe(tmp_path / "a.wav")
            assert model_cls.call_count == 2
            # Only the first load may wait for the internet.
            assert [c.kwargs["local_files_only"] for c in model_cls.call_args_list] == [False, True]

    def test_a_slow_first_download_does_not_count_as_idle(self):
        app = self._app(DictationApp.MODEL_IDLE_SECONDS + 1)
        app.model_status = "loading"
        app._load_model()
        app._release_idle_models()
        app.transcriber.unload.assert_not_called()

    def test_nothing_keeps_a_finished_dictation_alive(self):
        """It refers to the models, so after a settings change they stayed loaded."""
        import gc
        import threading
        import weakref

        app = self._app(0)
        app.processors = []
        app.transcriber.transcribe.return_value = "hello"
        app.recorder.audio_chunks = []
        app.recorder.stop.side_effect = lambda: np.zeros(16000, dtype=np.float32)
        lives = []

        class Live:
            texts = []

            def __init__(self, *_):
                lives.append(weakref.ref(self))

            def cancel(self):
                pass

            def finish(self, _audio):
                return None

        with patch("whisper_dictation.dictation_app.LiveTranscriber", Live):
            threading.Thread(target=app._worker_loop, daemon=True).start()
            app.commands.put("start")
            app.commands.put("stop")
            app.commands.join()
            app.wait_for_processing()
            gc.collect()
            assert [live() for live in lives] == [None]
        app.running = False

    def test_unload_does_not_wait_for_a_load_in_progress(self):
        from whisper_dictation.transcriber import Transcriber

        transcriber = Transcriber("base", load=False)
        with transcriber._load_lock:
            transcriber.unload()


class TestPermissionChecks:
    """They ran on the main thread every 2 seconds, all day."""

    def _app(self, permissions):
        app = make_app()
        app.permissions = permissions
        app.listener = MagicMock()
        return app

    @pytest.mark.parametrize("granted, seconds, checks", [
        (True, 4, False), (True, 6, True), (False, 1, False), (False, 3, True),
    ])
    def test_how_often(self, granted, seconds, checks):
        app = self._app(dict.fromkeys(("microphone", "input_monitoring", "accessibility"), granted))
        app._permissions_checked_at = time.monotonic() - seconds
        with patch.object(app, "_refresh_permissions") as refresh:
            app._check_permissions()
            if app._permission_check:
                app._permission_check.join(2)
        assert refresh.called is checks

    def test_a_slow_answer_does_not_block_or_pile_up(self):
        import threading

        app = self._app({})
        answer = threading.Event()
        with patch.object(app, "_refresh_permissions", side_effect=lambda: answer.wait(5)) as refresh:
            started = time.monotonic()
            for _ in range(3):
                app._permissions_checked_at = 0
                app._check_permissions()
            assert time.monotonic() - started < 1
            answer.set()
            app._permission_check.join(2)
        assert refresh.call_count == 1


    def test_checked_at_once_when_macos_disables_the_tap(self):
        app = self._app(dict.fromkeys(("microphone", "input_monitoring", "accessibility"), True))
        app.recorder.silent_seconds = 0.0
        app.listener_started_at = app._permissions_checked_at = time.monotonic()
        app.listener.ensure_tap_enabled.return_value = True
        with patch.object(app, "_refresh_permissions") as refresh, \
             patch("whisper_dictation.dictation_app.live_modifiers", return_value=set()):
            app.poll_health()
            app._permission_check.join(2)
        refresh.assert_called_once()


class TestHangReport:
    def test_reports_once_with_what_each_thread_does(self):
        app = make_app()
        with patch("whisper_dictation.dictation_app.faulthandler") as faulthandler:
            app._check_for_hang()  # not polling yet (starting up)
            app._polled_at = time.monotonic() - 5
            app._check_for_hang()
            faulthandler.dump_traceback.assert_not_called()
            app._polled_at = time.monotonic() - 60
            app._check_for_hang()
            app._check_for_hang()
        faulthandler.dump_traceback.assert_called_once()


class TestLogTimestamps:
    def test_each_line_gets_one(self):
        import io
        import re

        from whisper_dictation.log_format import TimestampedStream

        out = io.StringIO()
        stream = TimestampedStream(out)
        print("one\n\ntwo", file=stream)
        print("a", "b", file=stream)  # print() writes this in pieces
        stamp = r"\d\d-\d\d \d\d:\d\d:\d\d "
        assert re.fullmatch(f"{stamp}one\n\n{stamp}two\n{stamp}a b\n", out.getvalue())

    def test_terminal_output_stays_plain(self, monkeypatch):
        from whisper_dictation import log_format

        terminal = MagicMock()
        terminal.isatty.return_value = True
        monkeypatch.setattr(sys, "stdout", terminal)
        monkeypatch.setattr(sys, "stderr", terminal)
        log_format.install()
        assert sys.stdout is terminal


class TestSilentMicrophone:
    """The stream sometimes delivered only zeros, losing the whole dictation."""

    def _recorder(self, sd):
        self.streams = [MagicMock(active=True), MagicMock(active=True)]
        sd.InputStream.side_effect = self.streams
        recorder = AudioRecorder()
        recorder.start()
        return recorder

    @staticmethod
    def _deliver(recorder, level):
        recorder._audio_callback(np.full((512, 1), level, dtype=np.float32), 512, None, None)

    @patch("whisper_dictation.audio_recorder.sd")
    def test_reopens_and_keeps_recording(self, sd):
        recorder = self._recorder(sd)
        self._deliver(recorder, 0.0)
        recorder.reopen_if_silent()
        self.streams[0].close.assert_called_once()
        assert recorder.stream is self.streams[1]
        self._deliver(recorder, 0.1)
        assert recorder.stop().max() == pytest.approx(0.1)

    @patch("whisper_dictation.audio_recorder.sd")
    def test_a_quiet_room_is_not_a_dead_microphone(self, sd):
        recorder = self._recorder(sd)
        self._deliver(recorder, 0.004)  # the quietest seen from a working one
        recorder.reopen_if_silent()
        assert recorder.stream is self.streams[0]

    @patch("whisper_dictation.audio_recorder.sd")
    def test_silence_is_measured_in_audio_received(self, sd):
        recorder = self._recorder(sd)
        assert recorder.silent_seconds == 0
        for _ in range(50):
            self._deliver(recorder, 0.0)
        assert recorder.silent_seconds == pytest.approx(1.6)
        self._deliver(recorder, 0.01)
        assert recorder.silent_seconds == 0

    @patch("whisper_dictation.audio_recorder.sd")
    def test_a_replaced_stream_can_no_longer_record(self, sd):
        recorder = self._recorder(sd)
        recorder.reopen_if_silent()
        old, new = [c.kwargs["callback"] for c in sd.InputStream.call_args_list]
        block = np.ones((512, 1), dtype=np.float32)
        old(block, 512, None, None)
        assert recorder.audio_chunks == []
        new(block, 512, None, None)
        assert len(recorder.audio_chunks) == 1

    @patch("whisper_dictation.audio_recorder.sd")
    def test_does_nothing_once_the_recording_has_stopped(self, sd):
        recorder = self._recorder(sd)
        recorder.stop()
        recorder.reopen_if_silent()
        assert recorder.stream is self.streams[0]
        recorder.close()

    @patch("whisper_dictation.audio_recorder.sd")
    def test_a_microphone_that_sends_zeros_by_itself_is_left_alone(self, sd):
        """Noise gates do that; reopening each time would lose the first words."""
        recorder = self._recorder(sd)
        recorder.reopen_if_silent()
        for _ in range(50):
            self._deliver(recorder, 0.0)  # reopening didn't help
        recorder.stop()
        recorder.start()
        for _ in range(50):
            self._deliver(recorder, 0.0)
        assert recorder.silent_seconds == 0
        recorder.stop()
        recorder.start()
        self._deliver(recorder, 0.01)  # another microphone: normal again
        recorder.stop()
        recorder.start()
        for _ in range(50):
            self._deliver(recorder, 0.0)
        assert recorder.silent_seconds == pytest.approx(1.6)
        recorder.close()

    @patch("whisper_dictation.audio_recorder.sd")
    def test_a_dead_microphone_is_reopened_every_time(self, sd):
        recorder = self._recorder(sd)
        recorder.reopen_if_silent()
        self._deliver(recorder, 0.01)  # reopening helped
        recorder.stop()
        recorder.start()
        for _ in range(50):
            self._deliver(recorder, 0.0)
        assert recorder.silent_seconds == pytest.approx(1.6)
        recorder.close()

    def test_checked_once_per_recording(self):
        app = make_app()
        with app.lock:
            app._start_recording()
        app.recorder.silent_seconds = 0.0  # e.g. still opening
        app.recording_started_at -= 60
        app._check_microphone()
        assert list(app.commands.queue) == ["start"]
        app.recorder.silent_seconds = 2.0
        app._check_microphone()
        app._check_microphone()
        assert list(app.commands.queue) == ["start", "check_microphone"]
