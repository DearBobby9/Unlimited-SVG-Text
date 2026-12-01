# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "pillow==13.0.0",
#     "pyobjc-framework-Vision==13.1; sys_platform == 'darwin'",
# ]
# ///
"""Repair adjacent character swaps in editable SVG labels using the source image."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.parsers import expat

from PIL import Image, ImageFont, ImageOps
SVG = "http://www.w3.org/2000/svg}"
OPEN_TAG = re.compile(rb"""<[^>"']*(?:(?:"[^"]*"|'[^']*')[^>"']*)*>""")
ATTRIBUTE = re.compile(rb"""(\s+([^=\s]+)\s*=\s*)(["'])(.*?)\3""", re.DOTALL)
MAX_LABEL = 14
LABEL = re.compile(r"[A-Za-z0-9.,+/:()±-]{3," + str(MAX_LABEL) + r"}")
VIEW_PADDING = ((0.5, 0.35), (1.05, 0.5))


def open_rgb(path):
    # Match Baidu's infer_hf.py alpha and EXIF handling.
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(white, image).convert("RGB")


def write_svg_bytes(content, destination):
    with TemporaryDirectory(dir=destination.parent, prefix=".unlimited-svg-") as directory:
        staged = Path(directory) / "output.svg"
        staged.write_bytes(content)
        os.link(staged, destination)


@lru_cache(maxsize=128)
def label_font(size):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


@dataclass
class TextNode:
    opening: re.Match
    end: int
    label: str
    x: float
    y: float
    size: float
    length: float | None
    anchor: float


@dataclass
class TextCrop:
    box: tuple[int, int, int, int]
    center_x: float
    baseline_y: float
    width: float
    font_size: float

    def contains_text(self, observation):
        x0, y0, x1, y1 = self.box
        left, top, right, bottom = observation["box"]
        center_x = x0 + (left + right) / 2 * (x1 - x0)
        baseline_y = y0 + bottom * (y1 - y0)
        return (
            right > left and bottom > top
            and abs(center_x - self.center_x) <= self.width / 2
            and abs(baseline_y - self.baseline_y) <= self.font_size * 0.55
        )


def text_nodes(source):
    """Get the byte spans and inherited layout of simple visible SVG text nodes."""
    parser = expat.ParserCreate(namespace_separator="}")
    stack = []
    nodes = []
    canvas = None
    has_stylesheet = False

    def start(tag, attrs):
        nonlocal canvas, has_stylesheet
        if tag == SVG + "style":
            has_stylesheet = True
        is_root = not stack
        if is_root:
            if tag != SVG + "svg":
                raise ValueError("Expected a namespaced SVG document.")
            try:
                x, y, width, height = map(float, attrs.get("viewBox", "").replace(",", " ").split())
                viewport_width = float(attrs.get("width", str(width)).removesuffix("px"))
                viewport_height = float(attrs.get("height", str(height)).removesuffix("px"))
                if (
                    width == height and width > 0 and all(map(math.isfinite, (x, y, width)))
                    and 0 < viewport_width == viewport_height < math.inf
                ):
                    canvas = x, y, width
            except ValueError:
                pass

        _, _, parent_blocked, inherited = stack[-1] if stack else (0, {}, False, {})
        layout = inherited | {
            key: attrs[key] for key in ("font-size", "text-anchor") if key in attrs
        }
        blocked = (
            parent_blocked or tag not in {SVG + "svg", SVG + "g", SVG + "text"}
            or (not is_root and tag == SVG + "svg")
            or any(key in attrs for key in ("transform", "style", "class", "hidden", "rotate", "dx", "dy", "writing-mode"))
            or attrs.get("display") == "none" or attrs.get("visibility") in {"hidden", "collapse"}
            or attrs.get("opacity") in {"0", "0.0", "0%"}
        )
        stack.append((parser.CurrentByteIndex, attrs, blocked, layout))

    def end(tag):
        start_index, attrs, blocked, layout = stack.pop()
        if tag != SVG + "text" or blocked:
            return
        opening = OPEN_TAG.match(source, start_index)
        end_index = parser.CurrentByteIndex
        if opening is None or opening.group().endswith(b"/>") or opening.end() >= end_index:
            return
        label = source[opening.end():end_index].decode("utf-8")
        if not LABEL.fullmatch(label) or not re.search(r"[A-Za-z]", label) or not re.search(r"[0-9]", label):
            return

        try:
            x, y = float(attrs["x"]), float(attrs["y"])
            size = float(layout.get("font-size", "16").removesuffix("px"))
            length = attrs.get("textLength")
            length = float(length) if length else None
        except (KeyError, ValueError):
            return
        if not all(map(math.isfinite, (x, y, size))) or size <= 0:
            return
        if length is not None and (not math.isfinite(length) or length <= 0):
            return
        anchor = {"start": 0, "middle": 0.5, "end": 1}.get(layout.get("text-anchor", "start"))
        if anchor is None:
            return
        nodes.append(TextNode(opening, end_index, label, x, y, size, length, anchor))

    def processing_instruction(target, _):
        nonlocal has_stylesheet
        if target == "xml-stylesheet":
            has_stylesheet = True

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.ProcessingInstructionHandler = processing_instruction
    try:
        parser.Parse(source, True)
    except (expat.ExpatError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid UTF-8 SVG: {error}") from error
    return (None, []) if has_stylesheet else (canvas, nodes)


def clipped_crop(image, box):
    left, top, right, bottom = map(round, box)
    clipped = max(0, left), max(0, top), min(image.width, right), min(image.height, bottom)
    if clipped[2] - clipped[0] >= 2 and clipped[3] - clipped[1] >= 2:
        return clipped
    return None


def candidate_crops(image, canvas, nodes):
    x0, y0, side = canvas
    scale = max(image.size) / side
    x_offset = (side - image.width / scale) / 2
    y_offset = (side - image.height / scale) / 2
    for index, node in enumerate(nodes):
        # At 2048 pixels a 64-pixel line occupies one visual feature row.
        size = node.size
        if size > side / 32:
            continue
        width = node.length
        if width is None:
            width = label_font(max(1, round(size * 1024 / side))).getlength(node.label)
            width *= side / 1024
        left = node.x - x0 - x_offset - node.anchor * width
        baseline = node.y - y0 - y_offset
        box = tuple(value * scale for value in (
            left - 2.1 * size, baseline - 1.65 * size,
            left + width + 1.2 * size, baseline + 0.9 * size,
        ))
        clipped = clipped_crop(image, box)
        if clipped is not None:
            yield index, TextCrop(clipped, (left + width / 2) * scale, baseline * scale,
                                  width * scale, size * scale)


def read_crops(image, crops):
    if not crops:
        return {}
    with TemporaryDirectory(prefix="unlimited-svg-ocr-") as directory:
        paths = []
        for index, box in crops.items():
            crop = image.crop(box)
            scale = min(3, 768 / max(crop.size))
            size = tuple(max(1, round(dimension * scale)) for dimension in crop.size)
            path = Path(directory) / f"{index}.png"
            crop.resize(size, Image.Resampling.LANCZOS).save(path)
            paths.append(str(path))
        try:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--vision-worker", *paths],
                check=True, capture_output=True, text=True, timeout=60,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Apple Vision could not read the crops: {error.stderr.strip()}") from error
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Apple Vision timed out while reading the crops") from error
    return {int(Path(path).stem): items for path, items in json.loads(result.stdout).items()}


def recognize_with_vision(paths):
    import Vision
    from Foundation import NSDictionary, NSURL

    results = {}
    options = NSDictionary.dictionary()
    for path in paths:
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRevision_(Vision.VNRecognizeTextRequestRevision3)
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)
        request.setMinimumTextHeight_(0.005)
        url = NSURL.fileURLWithPath_(path)
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, options)
        success, error = handler.performRequests_error_([request], None)
        if not success:
            raise RuntimeError(str(error.localizedDescription()) if error else "Vision request failed")
        observations = []
        for result in request.results() or ():
            candidates = result.topCandidates_(1)
            if not candidates:
                continue
            candidate = candidates[0]
            (x, y), (width, height) = result.boundingBox()
            observations.append({
                "text": str(candidate.string()),
                "confidence": float(candidate.confidence()),
                "box": [x, 1 - (y + height), x + width, 1 - y],
            })
        results[path] = observations
    return results


def neighboring_swaps(label):
    return list(dict.fromkeys(
        [label] + [
            label[:i] + label[i + 1] + label[i] + label[i + 2:]
            for i in range(len(label) - 1)
        ]
    ))


def ocr_key(label):
    # OCR can confuse O with 0. Only the characters from the SVG may be written back.
    return label.translate(str.maketrans("O", "0"))


def confirm(candidate, candidates, reader, image, region, observation):
    import mlx.core as mx
    import numpy as np

    from experiments.local_text import CHAR_IDS, ctc_losses, prepare_crop

    x0, y0, x1, y1 = region
    left, top, right, bottom = observation["box"]
    left, right = x0 + left * (x1 - x0), x0 + right * (x1 - x0)
    top, bottom = y0 + top * (y1 - y0), y0 + bottom * (y1 - y0)
    height = bottom - top
    if height < 3:
        return False
    patches = []
    for horizontal, vertical in VIEW_PADDING:
        box = clipped_crop(image, (
            left - horizontal * height, top - vertical * height,
            right + horizontal * height, bottom + vertical * height,
        ))
        if box is None:
            return False
        patches.append(prepare_crop(image, box)[0])
    logits, _ = reader(mx.array(np.stack(patches)))
    labels = mx.array([[CHAR_IDS[char] for char in label] for label in candidates] * len(patches))
    lengths = mx.full((labels.shape[0],), len(candidate), dtype=mx.int32)
    losses = ctc_losses(mx.repeat(logits, len(candidates), axis=0), labels, lengths)
    scores = np.asarray(losses).reshape(len(patches), len(candidates))
    order = np.argsort(scores, axis=1)
    rows = np.arange(len(patches))
    return bool(
        np.all(order[:, 0] == candidates.index(candidate))
        and np.all(scores[rows, order[:, 1]] - scores[rows, order[:, 0]] >= 3.0)
    )


def repair_svg(source, image, reader=None):
    canvas, nodes = text_nodes(source)
    if canvas is None:
        return source, []
    crops = dict(candidate_crops(image, canvas, nodes))
    observations = read_crops(image, {index: crop.box for index, crop in crops.items()})
    patches = []
    edits = []
    for index, items in observations.items():
        node = nodes[index]
        candidates = neighboring_swaps(node.label)
        keys = Counter(map(ocr_key, candidates))
        crop = crops[index]
        matching = [
            item for item in items
            if item["confidence"] >= 0.8 and keys[ocr_key(item["text"])] and crop.contains_text(item)
        ]
        if len(matching) != 1:
            continue
        key = ocr_key(matching[0]["text"])
        if key == ocr_key(node.label) or keys[key] != 1:
            continue
        candidate = next(value for value in candidates if ocr_key(value) == key)
        if reader is not None and not confirm(candidate, candidates, reader, image, crop.box, matching[0]):
            continue

        new_text = candidate.encode()
        old_text = node.label.encode()

        def sync_ocr_attribute(match):
            if match[2] == b"data-ocr" and match[4] == old_text:
                return match[1] + match[3] + new_text + match[3]
            return match[0]

        opening = node.opening
        updated_tag = ATTRIBUTE.sub(sync_ocr_attribute, opening.group())
        patches.append((opening.start(), node.end, updated_tag + new_text))
        edits.append({
            "before": node.label, "after": candidate,
            "svg_anchor": [node.x, node.y], "source_crop": crop.box,
            "vision_text": matching[0]["text"],
        })
    for start, end, replacement in sorted(patches, reverse=True):
        source = source[:start] + replacement + source[end:]
    return source, edits


def repair_image_svg(source, image_path, weights=None):
    reader = None
    if weights is not None:
        from experiments.local_text import load_head

        reader = load_head(weights)
    return repair_svg(source, open_rgb(image_path), reader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("svg", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reader-weights", type=Path, help="Experimental CTC verifier (requires the full project).")
    args = parser.parse_args()
    try:
        if sys.platform != "darwin":
            raise RuntimeError("This repair command uses Apple Vision and requires macOS.")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError(f"Output already exists: {args.output}")
        result, edits = repair_image_svg(args.svg.read_bytes(), args.image, args.reader_weights)
        write_svg_bytes(result, args.output)
        print(json.dumps(edits, ensure_ascii=False, indent=2))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"unlimited-svg-repair: {error}\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--vision-worker"]:
        try:
            print(json.dumps(recognize_with_vision(sys.argv[2:]), ensure_ascii=False))
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            sys.exit(str(error))
    else:
        main()
