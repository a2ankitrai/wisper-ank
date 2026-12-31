"""Tests for the helper process that runs the grammar model."""

import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

from whisper_dictation import grammar_worker
from whisper_dictation.grammar_corrector import GramformerCorrector, LanguageToolCorrector
from whisper_dictation.grammar_worker import GrammarWorker

#: Speaks the worker's protocol without a model: fixes "buyed", dies on "crash".
FAKE = """
import json, sys
print(json.dumps("ready"), flush=True)
for line in sys.stdin:
    sentences = json.loads(line)
    if "crash" in sentences:
        sys.exit(1)
    if "hang" in sentences:
        import time; time.sleep(60)
    print(json.dumps([s.replace("buyed", "bought") for s in sentences]), flush=True)
"""


@pytest.fixture
def worker():
    worker = GrammarWorker([sys.executable, "-c", FAKE])
    yield worker
    worker.close()


def test_corrects_sentences_in_order(worker):
    assert worker.correct(["I buyed it.", "Café?"]) == ["I bought it.", "Café?"]
    assert worker.correct(["Again."]) == ["Again."]


def test_exits_on_close(worker):
    worker.close()
    assert worker.process.poll() is not None


def test_exits_when_the_app_dies(worker):
    """A killed app closes the pipe: no helper may be left behind."""
    worker.process.stdin.close()
    assert worker.process.wait(timeout=5) == 0


def test_hanging_worker_is_stopped(worker):
    worker.TIMEOUT = 0.3
    with pytest.raises(RuntimeError):
        worker.correct(["hang"])
    assert worker.process.wait(timeout=5) != 0


def test_worker_that_cannot_start_raises():
    with pytest.raises(RuntimeError):
        GrammarWorker([sys.executable, "-c", "import sys; sys.exit(3)"])


class TestGramformerUsesTheWorker:
    @pytest.fixture(autouse=True)
    def fake_worker(self):
        with patch.object(
            grammar_worker, "start",
            side_effect=lambda: GrammarWorker([sys.executable, "-c", FAKE]),
        ) as self.start:
            self.corrector = GramformerCorrector()
            yield
            self.corrector.unload()

    def test_keeps_spacing_between_sentences(self):
        assert self.corrector.correct("I buyed it.\n\nHe buyed two!") == "I bought it.\n\nHe bought two!"

    def test_unload_stops_it_and_the_next_use_restarts_it(self):
        self.corrector.warm_up()
        process = self.corrector._model.process
        self.corrector.unload()
        assert process.poll() is not None
        assert self.corrector.correct("I buyed it.") == "I bought it."
        assert self.start.call_count == 2

    def test_crash_keeps_the_text_and_recovers(self):
        assert self.corrector.correct("crash") == "crash"
        assert self.corrector.correct("I buyed it.") == "I bought it."

    def test_falls_back_to_pytorch(self):
        self.start.side_effect = RuntimeError("conversion failed")
        gramformer = MagicMock()
        with patch.dict(sys.modules, {
            "torch": MagicMock(), "transformers": MagicMock(), "gramformer": gramformer,
        }):
            self.corrector.warm_up()
            assert self.corrector._model is gramformer.Gramformer.return_value
            self.corrector.unload()  # idle: don't spend time on failing again
            self.corrector.warm_up()
        assert self.start.call_count == 1

    def test_unavailable_is_remembered(self):
        self.corrector._model = "unavailable"
        self.corrector.unload()
        assert self.corrector._model == "unavailable"


def test_starts_from_any_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    worker = GrammarWorker([
        sys.executable, "-c",
        "import json, whisper_dictation.grammar_worker; print(json.dumps('ready'))",
    ])
    worker.close()


def test_long_sentences_are_not_cut_off(tmp_path, capsys, monkeypatch):
    """The model stops after 64 tokens, and so does its tokenizer file."""
    import io
    import json

    import ctranslate2
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["gec:", *(f"w{i}" for i in range(100))]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="gec:"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.enable_truncation(64)
    tokenizer.save(str(tmp_path / "tokenizer.json"))

    def correct(batch, **_):  # "w2" makes it write too much, else it drops one word
        return [
            MagicMock(hypotheses=[["w1"] * 63 if "w2" in tokens else tokens[2:]])
            for tokens in batch
        ]

    long = " ".join(words[1:])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps([long, "w5 w6 w7", "w2"]) + "\n"))
    with patch.object(ctranslate2, "Translator") as translator:
        translator.return_value.translate_batch.side_effect = correct
        grammar_worker.main(str(tmp_path))
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == [long, "w6 w7", "w2"]


class TestConversion:
    def test_converts_once(self, tmp_path):
        target = tmp_path / "models" / "gramformer-int8"
        (target.parent / "converting-old").mkdir(parents=True)  # quit half-way

        def convert(command, **_):
            out = command[command.index("--output_dir") + 1]
            import pathlib

            pathlib.Path(out).mkdir(exist_ok=True)
            (pathlib.Path(out) / "model.bin").touch()
            return subprocess.CompletedProcess(command, 0)

        with patch.object(grammar_worker, "MODEL_DIR", target), \
             patch.object(grammar_worker.subprocess, "run", side_effect=convert) as run:
            assert grammar_worker.ensure_model() == target
            assert grammar_worker.ensure_model() == target
        run.assert_called_once()
        assert [p.name for p in target.parent.iterdir()] == ["gramformer-int8"]

    def test_failure_leaves_nothing_behind(self, tmp_path):
        target = tmp_path / "gramformer-int8"
        failed = subprocess.CompletedProcess([], 1, stderr="no torch")
        with patch.object(grammar_worker, "MODEL_DIR", target), \
             patch.object(grammar_worker.subprocess, "run", return_value=failed):
            with pytest.raises(RuntimeError, match="no torch"):
                grammar_worker.ensure_model()
        assert list(tmp_path.iterdir()) == []


def test_languagetool_unload_stops_its_server():
    corrector = LanguageToolCorrector()
    tool = corrector._tool = MagicMock()
    corrector.unload()
    tool.close.assert_called_once()
    assert corrector._tool is None
