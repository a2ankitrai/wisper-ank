"""Types text into the currently focused application using macOS CGEvents."""

from __future__ import annotations

import ctypes
import os
import time
from typing import Iterator

from ApplicationServices import (
    AXIsProcessTrusted,
    AXIsProcessTrustedWithOptions,
    kAXTrustedCheckOptionPrompt,
)
from Quartz import (
    CGEventCreateKeyboardEvent,
    CGEventPost,
    kCGHIDEventTap,
    CGEventSourceCreate,
    CGEventSetFlags,
    CGEventSetIntegerValueField,
    kCGEventSourceStateHIDSystemState,
    kCGEventSourceUserData,
)
from Quartz.CoreGraphics import CGEventKeyboardSetUnicodeString

from .keyboard import OWN_EVENT

# Not exposed by pyobjc; Carbon has no Python binding for this check.
_carbon = ctypes.CDLL(
    "/System/Library/Frameworks/Carbon.framework/Carbon"
)
_carbon.IsSecureEventInputEnabled.restype = ctypes.c_bool


def _ensure_accessibility_permission() -> None:
    """Request Accessibility access once, up front, if not already granted.

    Without this permission, CGEventPost silently drops every synthetic
    keystroke: transcription and processing still run, but no text ever
    appears anywhere, with no error raised. Passing the prompt option makes
    macOS show its native permission dialog immediately instead of leaving
    the user to discover this only after dictating into empty air.
    """
    trusted = AXIsProcessTrustedWithOptions(
        {kAXTrustedCheckOptionPrompt: True}
    )
    if not trusted:
        print(
            "⚠️  Accessibility permission is required to type dictated text.\n"
            "   Grant it in System Settings → Privacy & Security → "
            "Accessibility\n"
            "   (to WisperAnk, or to your terminal app if you started it from "
            "one), then restart WisperAnk."
        )


def _frontmost_pid() -> int | None:
    """PID of the app that currently has keyboard focus, if known."""
    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        return app.processIdentifier() if app else None
    except Exception:
        return None


def _frontmost_app_name() -> str:
    """Best-effort name of the app that currently has keyboard focus."""
    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        return app.localizedName() if app else "unknown"
    except Exception:
        return "unknown"


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


class TextTyper:
    """Types text into the currently focused application using macOS CGEvents."""

    #: Characters sent per key event. macOS drops anything past 20.
    CHUNK = 20

    def __init__(self, prompt: bool = False):
        self.source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState)
        self.focus_guard = True
        # For the rare app that only reads the first character of each event.
        self.chunk = 1 if os.environ.get("WISPERANK_SLOW_TYPING") == "1" else self.CHUNK
        if prompt:
            _ensure_accessibility_permission()

    def type_text(self, text: str) -> bool:
        """Type text into the focused app, a few characters per key event.

        Returns False if typing stopped early because the user switched to
        another app mid-way (the rest would have landed in the wrong place).
        """
        if not text:
            return True

        # Defense in depth: permission can be revoked mid-session (e.g. the
        # user removes the app from System Settings), and Secure Keyboard
        # Entry can be toggled on by any app at any time. Both silently
        # drop every keystroke with no exception, so re-check on every call.
        if not AXIsProcessTrusted():
            print(
                "⚠️  Accessibility permission not granted to this process; "
                "typed text will not appear anywhere."
            )
        if _carbon.IsSecureEventInputEnabled():
            print(
                f"⚠️  macOS Secure Keyboard Entry is active (frontmost app: "
                f"{_frontmost_app_name()}); synthetic typing is blocked "
                f"system-wide until it's turned off."
            )

        target = _frontmost_pid() if self.focus_guard else None
        for i, chunk in enumerate(self._chunks(text)):
            if i and target is not None and _frontmost_pid() != target:
                print("⚠️  Focus moved to another app; stopped typing")
                return False
            self._type_chunk(chunk)
            time.sleep(0.008)  # Small delay for reliability
        return True

    def _chunks(self, text: str) -> Iterator[str]:
        """Split text into pieces that fit one key event.

        Line breaks and tabs get an event of their own, as when pressed on a
        keyboard. Emoji count double (macOS counts UTF-16 units) and are
        never cut in half.
        """
        chunk, size = "", 0
        for char in text:
            width = _utf16_length(char)
            alone = char in "\n\r\t"
            if chunk and (alone or size + width > self.chunk):
                yield chunk
                chunk, size = "", 0
            if alone:
                yield char
            else:
                chunk += char
                size += width
        if chunk:
            yield chunk

    def _type_chunk(self, chunk: str):
        """Send one key press that types the whole chunk."""
        event_down = CGEventCreateKeyboardEvent(self.source, 0, True)
        event_up = CGEventCreateKeyboardEvent(self.source, 0, False)

        # Typing runs on a background thread, so the user may already be
        # holding modifiers again (e.g. starting the next dictation). Without
        # clearing the inherited flags those characters would be delivered as
        # keyboard shortcuts instead of text.
        CGEventSetFlags(event_down, 0)
        CGEventSetFlags(event_up, 0)

        # Our own hotkey listener sees these events too, and must ignore them.
        CGEventSetIntegerValueField(event_down, kCGEventSourceUserData, OWN_EVENT)
        CGEventSetIntegerValueField(event_up, kCGEventSourceUserData, OWN_EVENT)

        length = _utf16_length(chunk)
        CGEventKeyboardSetUnicodeString(event_down, length, chunk)
        CGEventKeyboardSetUnicodeString(event_up, length, chunk)

        CGEventPost(kCGHIDEventTap, event_down)
        CGEventPost(kCGHIDEventTap, event_up)
