import io
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from experiments import text_repair
from unlimited_svg import write_svg


class TextRepairTests(TestCase):
    image = Image.new("RGB", (1024, 1024))
    original = (
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">'
        b'<text x="490" y="182" font-size="13" text-anchor="middle" '
        b'data-ocr="GAO3x1,2">GAO3x1,2</text><path d="M1 2L3 4"/></svg>'
    )
    repaired = original.replace(b"GAO3x1,2", b"GA3Ox1,2")
    observation = {"text": "GA30x1,2", "box": [0.2, 0.35, 0.8, 0.69], "confidence": 1.0}

    def test_vision_only_reorders_but_does_not_replace_glyphs(self):
        with patch.object(text_repair, "read_crops", return_value={0: [self.observation]}):
            result, edits = text_repair.repair_svg(self.original, self.image)
        self.assertEqual(result, self.repaired)
        self.assertEqual(edits[0]["vision_text"], "GA30x1,2")

    def test_reject_reading_from_neighboring_label(self):
        for box in ([0.2, 0, 0.8, 0.2], [0, 0.35, 0.15, 0.69]):
            neighbor = {**self.observation, "box": box}
            with self.subTest(box=box), patch.object(text_repair, "read_crops", return_value={0: [neighbor]}):
                self.assertEqual(text_repair.repair_svg(self.original, self.image), (self.original, []))

    def test_stylesheet_skips_the_document(self):
        hidden = self.original.replace(b"<text", b"<style>text {display:none}</style><text", 1)
        external = b'<?xml-stylesheet href="diagram.css"?>' + self.original
        for svg in (hidden, external):
            with self.subTest(svg=svg), patch.object(text_repair, "read_crops") as reader:
                self.assertEqual(text_repair.repair_svg(svg, self.image), (svg, []))
                reader.assert_not_called()

    def test_conversion_result_survives_vision_failure(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "output.svg"
            message = io.StringIO()
            with (
                patch("unlimited_svg.convert", return_value=self.original.decode()),
                patch.object(text_repair, "repair_image_svg", side_effect=RuntimeError("Vision failed")),
                redirect_stderr(message),
            ):
                write_svg(SimpleNamespace(image=Path("example.png")), output, repair_text=True)
            self.assertEqual(output.read_bytes(), self.original + b"\n")
            self.assertIn("Text repair skipped", message.getvalue())
