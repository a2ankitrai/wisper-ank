"""The Gramformer model, compressed, in a small helper process.

Gramformer itself runs on PyTorch at full precision, which is slow and takes
over 1 GB of memory. This converts its model once to 8-bit for CTranslate2
(the engine faster-whisper uses), which is 2-4 times faster.

It runs in its own process because macOS keeps most of the model's memory
reserved after it is freed. When the process exits, all of it comes back.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

MODEL_REPO = "prithivida/grammar_error_correcter_v1"
MODEL_DIR = Path.home() / ".whisper_dictation" / "models" / "gramformer-int8"

#: The model never writes more than about 64 tokens (some 45 words) and silently
#: leaves out the rest, so a longer sentence would lose its end.
MAX_TOKENS = 60


def ensure_model() -> Path:
    """Path of the converted model, converting (and downloading) it the first time."""
    if (MODEL_DIR / "model.bin").exists():
        return MODEL_DIR
    print("⏳ Preparing the grammar model (first time only)...")
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    for leftover in MODEL_DIR.parent.glob("converting-*"):  # we quit while converting
        shutil.rmtree(leftover, ignore_errors=True)
    # Convert next to the final place, then rename: never leaves half a model.
    temp = Path(tempfile.mkdtemp(prefix="converting-", dir=MODEL_DIR.parent))
    try:
        # A separate process, so PyTorch never gets loaded into the app.
        result = subprocess.run(
            [
                sys.executable, "-m", "ctranslate2.converters.transformers",
                "--model", MODEL_REPO,
                "--output_dir", str(temp),
                "--quantization", "int8",
                "--copy_files", "tokenizer.json",
                "--force",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace",
        )
        if result.returncode != 0:
            raise RuntimeError(f"couldn't convert the grammar model: {result.stderr[-500:]}")
        shutil.rmtree(MODEL_DIR, ignore_errors=True)
        temp.rename(MODEL_DIR)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return MODEL_DIR


def start() -> GrammarWorker:
    return GrammarWorker([sys.executable, "-m", "whisper_dictation.grammar_worker", str(ensure_model())])


class GrammarWorker:
    """The app's side: sends sentences to the helper process and reads them back."""

    #: Seconds before a request is given up on (10 minutes of speech takes ~10).
    TIMEOUT = 120.0

    def __init__(self, command: list[str]):
        env = {
            **os.environ,
            # Without these the process grows by 100 MB of freed memory.
            "MallocSpaceEfficient": "1",
            "MallocLargeCache": "0",
        }
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", env=env,
            cwd=Path(__file__).parent.parent,  # where -m finds our package
        )
        try:
            self._read()  # "ready", once the model is loaded
        except Exception:
            self.close()
            raise

    def _read(self):
        """One JSON line from the process. Raises if it died or hangs."""
        timer = threading.Timer(self.TIMEOUT, self.process.kill)
        timer.daemon = True
        timer.start()
        try:
            line = self.process.stdout.readline()
        finally:
            timer.cancel()
        if not line:
            raise RuntimeError("the grammar process stopped")
        return json.loads(line)

    def correct(self, sentences: list[str]) -> list[str]:
        self.process.stdin.write(json.dumps(sentences) + "\n")
        self.process.stdin.flush()
        return self._read()

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout):
            try:
                pipe.close()
            except OSError:
                pass


def main(model_dir: str) -> None:
    """The helper process: a JSON list of sentences per line in, the same out."""
    import ctranslate2
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    tokenizer.no_truncation()  # its file says to drop everything after 64 tokens
    translator = ctranslate2.Translator(model_dir, device="cpu", compute_type="int8", intra_threads=4)
    print(json.dumps("ready"), flush=True)
    # Ends when the app closes the pipe, which also happens if it is killed.
    for line in sys.stdin:
        sentences = json.loads(line)
        tokens = [tokenizer.encode("gec: " + s).tokens for s in sentences]
        todo = [i for i, t in enumerate(tokens) if len(t) <= MAX_TOKENS]
        results = translator.translate_batch(
            [tokens[i] for i in todo],
            beam_size=1,
            max_batch_size=16,
            max_decoding_length=256,
        )
        for i, result in zip(todo, results):
            output = result.hypotheses[0]
            if len(output) <= MAX_TOKENS:
                ids = [tokenizer.token_to_id(t) for t in output]
                sentences[i] = tokenizer.decode(ids).strip()
        print(json.dumps(sentences), flush=True)  # too long ones as they were


if __name__ == "__main__":
    main(sys.argv[1])
