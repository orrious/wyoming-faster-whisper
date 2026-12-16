"""Exercise lazy CUDA failures without GPU hardware."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from wyoming_faster_whisper.faster_whisper_handler import FasterWhisperTranscriber

OOM = "CUDA failed with error out of memory"


def interrupted():
    yield SimpleNamespace(text="partial")
    raise RuntimeError(OOM)


class TestCudaRetry(TestCase):
    def setUp(self):
        self.engine = object.__new__(FasterWhisperTranscriber)
        self.engine.model = Mock()
        self.engine.vad_filter = False
        self.engine.vad_parameters = None
        self.engine.task = None

    @patch("wyoming_faster_whisper.faster_whisper_handler.time.sleep")
    def test_retry_discards_partial_output(self, sleep):
        self.engine.model.transcribe.side_effect = [
            (interrupted(), None),
            ([SimpleNamespace(text="complete")], None),
        ]
        self.assertEqual(self.engine.transcribe("test.wav", "en"), "complete")
        sleep.assert_called_once_with(0.5)

    def test_persistent_failure(self):
        self.engine.model.transcribe.side_effect = RuntimeError(OOM)
        with self.assertRaisesRegex(RuntimeError, OOM):
            self.engine.transcribe("test.wav", "en")
        self.assertEqual(self.engine.model.transcribe.call_count, 2)

    def test_other_errors_propagate(self):
        self.engine.model.transcribe.side_effect = RuntimeError("bad input")
        with self.assertRaisesRegex(RuntimeError, "bad input"):
            self.engine.transcribe("test.wav", "en")
        self.engine.model.transcribe.assert_called_once()
