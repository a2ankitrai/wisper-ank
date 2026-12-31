"""Audio recording from the microphone."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd


class AudioRecorder:
    """Records audio from the microphone.

    The input stream is opened on the first recording and kept open while
    dictation is in use. Opening/closing a CoreAudio stream for every
    dictation is what used to deadlock inside PortAudio (`sounddevice.abort()`
    never returning), which wedged the hotkey and left the microphone dead
    until a restart. Starting and stopping a recording is just a flag flip,
    which also means no audio is lost while the device spins up.

    After `idle_release` seconds without a recording the stream is closed,
    so macOS's orange "microphone in use" light doesn't stay on all day.
    """

    IDLE_RELEASE_SECONDS = 120.0

    #: A working microphone always picks up some noise. Below this level the
    #: stream is dead: it sometimes delivers only zeros (seen with a USB webcam).
    SILENCE_LEVEL = 1e-4

    def __init__(self, sample_rate: int = 16000, idle_release: float | None = IDLE_RELEASE_SECONDS):
        self.sample_rate = sample_rate
        self.idle_release = idle_release
        self.recording = False
        self.heard_sound = False  # anything at all, since recording started
        self._silent_samples = 0  # received before heard_sound, since (re)opening
        self._reopened = False  # during this recording
        # Some microphones send zeros until somebody speaks (noise gates, virtual
        # and muted ones). Reopening those doesn't help, and loses speech.
        self._sends_zeros = False
        self._opened = 0  # streams opened so far; only the last one may record
        self.audio_chunks: list[np.ndarray] = []
        self.stream = None
        self.lock = threading.Lock()
        self._idle_timer: threading.Timer | None = None
        # Threads inside a PortAudio call that may still be blocked.
        self._portaudio_threads: list[threading.Thread] = []

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"⚠️  Audio status: {status}", file=sys.stderr)
        # Grab the buffer *before* re-checking the flag and never take the
        # lock here: this runs on PortAudio's real-time thread. Reading in
        # this order means a callback that races with stop() appends to the
        # list that was just swapped out (and discarded) instead of leaking
        # audio into the next recording.
        chunks = self.audio_chunks
        if self.recording:
            chunks.append(indata.copy())
            if not self.heard_sound:
                if np.abs(indata).max() > self.SILENCE_LEVEL:
                    self.heard_sound = True
                else:
                    self._silent_samples += len(indata)

    def _ensure_stream(self):
        """Open the shared input stream, or replace it if it died."""
        stream = self.stream
        if stream is not None:
            try:
                if stream.active:
                    return
            except Exception:
                pass
            # Dead stream (device unplugged, sample rate changed...): drop it
            # in the background, since closing it may block.
            self.stream = None
            self._close_stream(stream)

        try:
            stream = self._open_stream()
        except Exception as e:
            print(f"⚠️  Microphone didn't open ({e}); refreshing audio devices", file=sys.stderr)
            if not self._reset_portaudio():
                raise
            stream = self._open_stream()
        self.stream = stream
        print("🎙️  Microphone opened")

    @property
    def silent_seconds(self) -> float:
        """Seconds of zeros received, if the microphone seems to be dead, else 0."""
        if not self.recording or self.heard_sound or self._sends_zeros:
            return 0.0
        return self._silent_samples / self.sample_rate

    def _learn_from_silence(self) -> None:
        """Remember if reopening the microphone was no use (see _sends_zeros)."""
        if self._silent_samples > self.sample_rate / 2:
            if self._reopened:
                self._sends_zeros = True
        elif self.heard_sound:
            self._sends_zeros = False

    def _open_stream(self):
        self._opened += 1
        this = self._opened

        def callback(*args):
            # A stream that is slow to close must not add to the recording.
            if self._opened == this:
                self._audio_callback(*args)

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=callback,
        )
        stream.start()
        return stream

    def _reset_portaudio(self, timeout: float = 5.0) -> bool:
        """Restart PortAudio so it sees the current audio devices.

        PortAudio lists devices once, when it starts. After the microphone
        changes (headset or dock unplugged, sleep) the default device it
        remembers may be gone, and every open fails until it is restarted.

        Returns False if that isn't possible: restarting it under a stream
        that is still closing could crash.
        """
        if any(t.is_alive() for t in self._portaudio_threads):
            return False
        ok = threading.Event()

        def reset():
            try:
                sd._terminate()
            except Exception:
                pass  # already shut down; starting it again is what matters
            try:
                sd._initialize()
                ok.set()
            except Exception as e:
                print(f"⚠️  Could not restart audio: {e}", file=sys.stderr)

        self._run_portaudio(reset, timeout)
        return ok.is_set()

    def _run_portaudio(self, call, timeout: float) -> bool:
        """Run a PortAudio call that may block forever. True if it finished."""
        thread = threading.Thread(target=call, daemon=True)
        self._portaudio_threads = [t for t in self._portaudio_threads if t.is_alive()]
        self._portaudio_threads.append(thread)
        thread.start()
        thread.join(timeout)
        return not thread.is_alive()

    def start(self):
        """Start capturing audio into the buffer."""
        with self.lock:
            self._cancel_idle_timer()
            self.audio_chunks = []
            self.heard_sound = False
            self._silent_samples = 0
            self._reopened = False
            self.recording = True

        try:
            self._ensure_stream()
        except Exception:
            with self.lock:
                self.recording = False
            raise

    def reopen_if_silent(self) -> None:
        """Reopen the microphone if this recording is getting only zeros.

        Call from the thread that starts and stops recordings.
        """
        if not self.recording or self.heard_sound:
            return
        print("⚠️  The microphone delivers only silence, reopening it", file=sys.stderr)
        stream, self.stream = self.stream, None
        if stream is not None:
            self._close_stream(stream)
        self._reset_portaudio()
        self._silent_samples = 0
        self._reopened = True
        try:
            self._ensure_stream()
        except Exception:
            with self.lock:
                self.recording = False
            raise

    def stop(self) -> np.ndarray | None:
        """Stop capturing and return the recorded audio.

        The stream stays open for a while; see the class docstring.
        """
        with self.lock:
            if self.recording:
                self._learn_from_silence()
            self.recording = False
            chunks, self.audio_chunks = self.audio_chunks, []
            self._schedule_idle_release()

        if not chunks:
            return None

        audio = np.concatenate(chunks, axis=0).flatten()
        return audio

    def _cancel_idle_timer(self) -> None:
        """Call with self.lock held."""
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_release(self) -> None:
        """Call with self.lock held."""
        self._cancel_idle_timer()
        if self.idle_release is None or self.stream is None:
            return
        timer = threading.Timer(self.idle_release, self._release_if_idle)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _release_if_idle(self) -> None:
        """Close the stream unless a recording started in the meantime."""
        with self.lock:
            if self.recording or self._idle_timer is None:
                return
            self._idle_timer = None
            stream, self.stream = self.stream, None
        if stream is None:
            return
        if self._close_stream(stream):
            print("🎙️  Microphone released after idle time")
        else:
            print("⚠️  Audio device did not release in time", file=sys.stderr)

    def close(self):
        """Release the microphone (called on shutdown)."""
        with self.lock:
            self._cancel_idle_timer()
            self.recording = False
        stream, self.stream = self.stream, None
        if stream is not None and not self._close_stream(stream):
            print(
                "⚠️  Audio device did not release in time, continuing anyway",
                file=sys.stderr,
            )

    def _close_stream(self, stream, timeout: float = 2.0) -> bool:
        """Abort and close a stream, giving up after `timeout` seconds.

        PortAudio can block forever here, so it never runs on a thread we
        care about.
        """

        def closer():
            try:
                stream.abort()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

        return self._run_portaudio(closer, timeout)

    def save_wav(self, audio: np.ndarray, path: Path):
        """Save audio to WAV file.

        Samples are clipped before the int16 conversion; without that, a
        loud passage above 1.0 would wrap around and turn into noise that
        Whisper cannot transcribe.
        """
        import wave

        audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())
