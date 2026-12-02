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

    def whole_observation(self, svg, index, text):
        canvas, nodes = text_repair.text_nodes(svg)
        box, _ = text_repair.label_geometry(nodes[index], canvas, self.image)
        return {"text": text, "box": [value / 1024 for value in box], "confidence": 1.0}

    def test_vision_only_reorders_but_does_not_replace_glyphs(self):
        with (
            patch.object(text_repair, "read_full_image", return_value=([], [])),
            patch.object(text_repair, "read_crops", return_value={0: [self.observation]}),
        ):
            result, edits = text_repair.repair_svg(self.original, self.image)
        self.assertEqual(result, self.repaired)
        self.assertEqual(edits[0]["vision_text"], "GA30x1,2")

    def test_reject_reading_from_neighboring_label(self):
        for box in ([0.2, 0, 0.8, 0.2], [0, 0.35, 0.15, 0.69]):
            neighbor = {**self.observation, "box": box}
            with (
                self.subTest(box=box),
                patch.object(text_repair, "read_full_image", return_value=([], [])),
                patch.object(text_repair, "read_crops", return_value={0: [neighbor]}),
            ):
                self.assertEqual(text_repair.repair_svg(self.original, self.image), (self.original, []))

    def test_stylesheet_skips_the_document(self):
        hidden = self.original.replace(b"<text", b"<style>text {display:none}</style><text", 1)
        external = b'<?xml-stylesheet href="diagram.css"?>' + self.original
        for svg in (hidden, external):
            with self.subTest(svg=svg), patch.object(text_repair, "read_full_image") as reader:
                self.assertEqual(text_repair.repair_svg(svg, self.image), (svg, []))
                reader.assert_not_called()

    def test_transform_order_and_rotation_center(self):
        matrix = text_repair.affine("translate(10, 20) rotate(90, 2, 3) scale(2)")
        for actual, expected in zip(matrix, (0, 2, -2, 0, 15, 21), strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertIsNone(text_repair.affine("translate(10) invalid(3)"))

    def test_matching_views_repair_a_rotated_digit_and_keep_formatting(self):
        svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">'
            b'<g transform="translate(32 48)"><text x="190" y="210" font-size="44" '
            b'transform="rotate(-5)" data-ocr="(4.1)">(4.1)</text></g></svg>'
        )
        read = self.whole_observation(svg, 0, "(1.1)")
        with patch.object(text_repair, "read_full_image", return_value=([read], [read])):
            corrected, report = text_repair.repair_svg(svg, self.image, with_report=True)
        self.assertEqual(corrected, svg.replace(b"(4.1)", b"(1.1)"))
        self.assertEqual([edit["kind"] for edit in report["edits"]], ["digit"])
        self.assertFalse(report["suggestions"])

        for other in ("(7.1)", "(1,1)"):
            conflicting = {**read, "text": other}
            with patch.object(text_repair, "read_full_image", return_value=([read], [conflicting])):
                self.assertEqual(text_repair.repair_svg(svg, self.image), (svg, []))

    def test_duplicate_svg_labels_make_ocr_assignment_ambiguous(self):
        svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">'
            b'<text x="190" y="210" font-size="44">(4.1)</text>'
            b'<text x="190" y="210" font-size="44">(4.1)</text></svg>'
        )
        read = self.whole_observation(svg, 0, "(1.1)")
        with patch.object(text_repair, "read_full_image", return_value=([read], [read])):
            result, report = text_repair.repair_svg(svg, self.image, with_report=True)
        self.assertEqual(result, svg)
        self.assertEqual(report["matched"], 0)

    def test_missing_small_label_view_can_be_confirmed_by_a_local_crop(self):
        svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">'
            b'<text x="190" y="210" font-size="15">(4.1)</text></svg>'
        )
        read = self.whole_observation(svg, 0, "(1.1)")

        def local_read(_image, crops):
            if not crops:
                return {}
            left, top, right, bottom = crops[0]
            x0, y0, x1, y1 = (value * 1024 for value in read["box"])
            return {0: [{**read, "box": [
                (x0 - left) / (right - left), (y0 - top) / (bottom - top),
                (x1 - left) / (right - left), (y1 - top) / (bottom - top),
            ]}]}

        with (
            patch.object(text_repair, "read_full_image", return_value=([read], [])),
            patch.object(text_repair, "read_crops", side_effect=local_read),
        ):
            corrected, _ = text_repair.repair_svg(svg, self.image)
        self.assertEqual(corrected, svg.replace(b"(4.1)", b"(1.1)"))

    def test_suggestions_require_acceptance_and_escape_xml(self):
        svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">'
            b'<text x="210" y="230" font-size="24" data-ocr="R&amp;D">R&amp;D</text></svg>'
        )
        read = self.whole_observation(svg, 0, '<R "D">')
        with patch.object(text_repair, "read_full_image", return_value=([read], [read])):
            result, report = text_repair.repair_svg(svg, self.image, with_report=True)
            self.assertEqual(result, svg)
            suggestion, = report["suggestions"]
            self.assertEqual(suggestion["after"], '<R "D">')
            with self.assertRaisesRegex(ValueError, "unavailable"):
                text_repair.repair_svg(svg, self.image, accept=["unknown"])
            updated, edits = text_repair.repair_svg(svg, self.image, accept=[suggestion["id"]])
        self.assertEqual(edits[0]["kind"], "confirmed")
        self.assertIn(b'data-ocr="&lt;R &quot;D&quot;&gt;"', updated)
        self.assertIn(b'>&lt;R "D"&gt;</text>', updated)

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
