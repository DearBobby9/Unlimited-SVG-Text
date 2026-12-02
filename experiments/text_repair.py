# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "pillow==13.0.0",
#     "pyobjc-framework-Vision==13.1; sys_platform == 'darwin'",
# ]
# ///
"""Check editable SVG labels against the source image with Apple Vision."""

import argparse
import hashlib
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
from xml.sax.saxutils import escape

from PIL import Image, ImageFont, ImageOps


SVG = "http://www.w3.org/2000/svg}"
OPEN_TAG = re.compile(rb"""<[^>"']*(?:(?:"[^"]*"|'[^']*')[^>"']*)*>""")
ATTRIBUTE = re.compile(rb"""(\s+([^=\s]+)\s*=\s*)(["'])(.*?)\3""", re.DOTALL)
MAX_LABEL = 14
LABEL = re.compile(r"[A-Za-z0-9.,+/:()±-]{3," + str(MAX_LABEL) + r"}")
NUMERIC_LABEL = re.compile(r"\(?[+−±-]?(?:[0-9]+(?:[.,:][0-9]+)*|[.,][0-9]+)\)?(?: ?(?:[%°]|[A-Za-zµμ]{1,6}))?")
TRANSFORM = re.compile(r"([A-Za-z]+)\s*\(([^()]*)\)")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
IDENTITY = (1, 0, 0, 1, 0, 0)
LAYOUT_ATTRIBUTES = ("font-size", "text-anchor", "font-family", "font-style", "font-weight", "letter-spacing")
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
    transform: tuple[float, ...]
    transformed: bool
    mirror_ocr: bool
    layout: dict


def compose(left, right):
    a, b, c, d, e, f = left
    g, h, i, j, k, m = right
    return (
        a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j,
        a * k + c * m + e, b * k + d * m + f,
    )


def affine(value):
    matrix, end = IDENTITY, 0
    for op in TRANSFORM.finditer(value):
        if value[end:op.start()].strip(" ,\t\r\n"):
            return None
        end = op.end()
        name, arguments = op.groups()
        if NUMBER.sub("", arguments).strip(" ,\t\r\n"):
            return None
        numbers = [float(x) for x in NUMBER.findall(arguments)]
        if not all(map(math.isfinite, numbers)):
            return None
        if name == "matrix" and len(numbers) == 6:
            part = tuple(numbers)
        elif name == "translate" and len(numbers) in (1, 2):
            x, y = (numbers + [0])[:2]
            part = (1, 0, 0, 1, x, y)
        elif name == "scale" and len(numbers) in (1, 2):
            part = (numbers[0], 0, 0, numbers[-1], 0, 0)
        elif name == "rotate" and len(numbers) in (1, 3):
            angle = math.radians(numbers[0])
            x, y = numbers[1:] or (0, 0)
            cosine, sine = math.cos(angle), math.sin(angle)
            part = (cosine, sine, -sine, cosine, x - cosine * x + sine * y, y - sine * x - cosine * y)
        else:
            return None
        matrix = compose(matrix, part)
    return matrix if end and not value[end:].strip() and all(map(math.isfinite, matrix)) else None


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

        _, _, parent_blocked, inherited, parent_matrix, transformed, _ = (
            stack[-1] if stack else (0, {}, False, {}, IDENTITY, False, None)
        )
        layout = inherited | {key: attrs[key] for key in LAYOUT_ATTRIBUTES if key in attrs}
        part = affine(attrs["transform"]) if "transform" in attrs else IDENTITY
        blocked = (
            parent_blocked or part is None or tag not in {SVG + "svg", SVG + "g", SVG + "text"}
            or (not is_root and tag == SVG + "svg")
            or any(key in attrs for key in ("style", "class", "hidden", "rotate", "dx", "dy", "writing-mode"))
            or attrs.get("display") == "none" or attrs.get("visibility") in {"hidden", "collapse"}
            or attrs.get("opacity") in {"0", "0.0", "0%"}
        )
        matrix = compose(parent_matrix, part) if not blocked else IDENTITY
        stack.append((parser.CurrentByteIndex, attrs, blocked, layout, matrix,
                      transformed or "transform" in attrs, [] if tag == SVG + "text" else None))

    def characters(value):
        parts = stack[-1][-1] if stack else None
        if parts is not None:
            parts.append(value)

    def end(tag):
        start_index, attrs, blocked, layout, matrix, transformed, parts = stack.pop()
        if tag != SVG + "text" or blocked:
            return
        opening = OPEN_TAG.match(source, start_index)
        end_index = parser.CurrentByteIndex
        if opening is None or opening.group().endswith(b"/>") or opening.end() >= end_index:
            return
        raw = source[opening.end():end_index]
        label = "".join(parts)
        if b"<" in raw or not label.strip():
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
        nodes.append(TextNode(opening, end_index, label, x, y, size, length, anchor, matrix,
                              transformed, attrs.get("data-ocr") == label, layout))

    def processing_instruction(target, _):
        nonlocal has_stylesheet
        if target == "xml-stylesheet":
            has_stylesheet = True

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = characters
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
        if (size > side / 32 or node.transformed or not LABEL.fullmatch(node.label)
            or not re.search(r"[A-Za-z]", node.label) or not re.search(r"[0-9]", node.label)):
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


def run_vision(paths):
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--vision-worker", *paths],
            check=True, capture_output=True, text=True, timeout=60,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Apple Vision could not read the image: {error.stderr.strip()}") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Apple Vision timed out while reading the image") from error
    return json.loads(result.stdout)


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
        return {int(Path(path).stem): items for path, items in run_vision(paths).items()}


def read_full_image(image):
    with TemporaryDirectory(prefix="unlimited-svg-full-ocr-") as directory:
        paths = []
        edge = max(image.size)
        for index, target in enumerate((min(edge, 2048), min(2 * edge, 4096))):
            size = tuple(max(1, round(dimension * target / edge)) for dimension in image.size)
            path = Path(directory) / f"{index}.png"
            image.resize(size, Image.Resampling.LANCZOS).save(path)
            paths.append(str(path))
        result = run_vision(paths)
    return result[paths[0]], result[paths[1]]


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
            left, right = result.topLeft(), result.topRight()
            observations.append({
                "text": str(candidate.string()),
                "confidence": float(candidate.confidence()),
                "box": [x, 1 - (y + height), x + width, 1 - y],
                "direction": [right.x - left.x, left.y - right.y],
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


def swap_changes(image, canvas, nodes, reader):
    crops = dict(candidate_crops(image, canvas, nodes))
    observations = read_crops(image, {index: crop.box for index, crop in crops.items()})
    changes = {}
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
        changes[index] = {
            "before": node.label, "after": candidate,
            "svg_anchor": [node.x, node.y], "source_crop": crop.box,
            "vision_text": matching[0]["text"], "kind": "swap",
        }
    return changes


@lru_cache(maxsize=256)
def layout_font(size, family, italic, bold):
    aliases = {"brush script mt": "Brush Script", "cursive": "Brush Script",
               "sans-serif": "Arial", "serif": "Times New Roman", "monospace": "Courier New"}
    suffix = (" Bold" if bold else "") + (" Italic" if italic else "")
    for name in family.split(","):
        name = name.strip(" '\"")
        name = aliases.get(name.casefold(), name)
        if not re.fullmatch(r"[A-Za-z0-9 _-]+", name):
            continue
        for variant in dict.fromkeys((name + suffix, name)):
            try:
                return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{variant}.ttf", size)
            except OSError:
                continue
    return label_font(size)


def label_geometry(node, canvas, image):
    x0, y0, side = canvas
    scale = max(image.size) / side
    a, b, c, d, e, f = node.transform
    if a * d - b * c <= 0 or not all(map(math.isfinite, node.transform)):
        return None
    angle = math.degrees(math.atan2(b, a))
    weight = node.layout.get("font-weight", "")
    # Font measurements are approximate, so do not use them as sole evidence.
    font_size = max(1, round(min(512, node.size / side * 1024)))
    font = layout_font(font_size, node.layout.get("font-family", "Arial"),
                       node.layout.get("font-style") in {"italic", "oblique"},
                       weight in {"bold", "bolder", "600", "700", "800", "900"})
    ratio = node.size / font_size
    text = " ".join(node.label.split())
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    advance = font.getlength(text) * ratio
    spacing = node.layout.get("letter-spacing", "0").removesuffix("px")
    gap = float(spacing) if NUMBER.fullmatch(spacing) else 0
    width = node.length or advance + gap * max(0, len(text) - 1)
    if width <= 0 or not math.isfinite(width):
        return None
    x = node.x - node.anchor * width
    start = x + min(0, left * ratio)
    end = x + width + max(0, right * ratio - advance)
    pad = node.size * 0.08
    dx, dy = [(max(image.size) - dimension) / 2 for dimension in image.size]
    points = [
        ((a * px + c * py + e - x0) * scale - dx, (b * px + d * py + f - y0) * scale - dy)
        for px in (start, end) for py in (node.y + top * ratio - pad, node.y + bottom * ratio + pad)
    ]
    xs, ys = zip(*points, strict=True)
    box = (min(xs), min(ys), max(xs), max(ys))
    return (box, angle) if all(map(math.isfinite, box)) else None


def intersection_over_union(first, second):
    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    overlap = area((max(first[0], second[0]), max(first[1], second[1]),
                    min(first[2], second[2]), min(first[3], second[3])))
    union = area(first) + area(second) - overlap
    return overlap / union if union else 0


def match_view(observations, geometry, image):
    matches = {}
    for item in observations:
        text = " ".join(item["text"].split())
        if not text or item["confidence"] < 0.8:
            continue
        box = tuple(value * image.size[i % 2] for i, value in enumerate(item["box"]))
        ranked = sorted(((intersection_over_union(box, target), index)
                         for index, (target, _) in geometry.items()), reverse=True)
        overlap, index = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else 0
        if overlap < 0.5 or overlap - second < 0.2:
            continue
        if "direction" in item:
            x, y = item["direction"]
            angle = math.degrees(math.atan2(y * image.height, x * image.width))
            difference = (angle - geometry[index][1] + 180) % 360 - 180
            if abs(difference) > 25:
                continue
        matches.setdefault(index, []).append((text, box))
    return {index: reading[0] for index, reading in matches.items() if len(reading) == 1}


def is_digit_replacement(before, after):
    if not NUMERIC_LABEL.fullmatch(before) or len(before) != len(after):
        return False
    changes = [(old, new) for old, new in zip(before, after, strict=True) if old != new]
    return len(changes) == 1 and all(char in "0123456789" for char in changes[0])


def check_small_labels(image, geometry, single_view):
    crops = {}
    for index in single_view:
        left, top, right, bottom = geometry[index][0]
        height = bottom - top
        if 0 < height < 20:
            box = clipped_crop(image, (left - 2 * height, top - height, right + 2 * height, bottom + height))
            if box is not None:
                crops[index] = box
    matches = {}
    for index, items in read_crops(image, crops).items():
        left, top, right, bottom = crops[index]
        scale_x, scale_y = (right - left) / image.width, (bottom - top) / image.height
        offset_x, offset_y = left / image.width, top / image.height
        projected = []
        for item in items:
            x0, y0, x1, y1 = item["box"]
            direction_x, direction_y = item.get("direction", (1, 0))
            projected.append({**item, "box": (
                offset_x + x0 * scale_x, offset_y + y0 * scale_y,
                offset_x + x1 * scale_x, offset_y + y1 * scale_y,
            ), "direction": (direction_x * scale_x, direction_y * scale_y)})
        if reading := match_view(projected, geometry, image).get(index):
            matches[index] = reading
    return matches


def changes_from_views(image, canvas, nodes):
    geometry = {i: result for i, node in enumerate(nodes)
                if (result := label_geometry(node, canvas, image)) is not None}
    if not geometry:
        return 0, {}, {}
    native, enlarged = (match_view(view, geometry, image) for view in read_full_image(image))
    single_view = (native | enlarged).keys() - (native.keys() & enlarged.keys())
    cropped = check_small_labels(image, geometry, single_view) if single_view else {}
    matches = {}
    for index, (text, box) in (enlarged | native).items():
        second = cropped.get(index) if index in single_view else enlarged[index]
        if second is not None and text == second[0] and intersection_over_union(box, second[1]) >= 0.5:
            matches[index] = (text, box)
    return len(geometry), matches, geometry


def apply_changes(source, nodes, changes):
    patches = []
    for index, edit in changes.items():
        node = nodes[index]
        replacement = edit["after"]
        opening = node.opening
        tag = opening.group()
        if node.mirror_ocr:
            attribute = escape(replacement, {'"': "&quot;", "'": "&apos;"}).encode()
            tag = ATTRIBUTE.sub(
                lambda match: match[1] + match[3] + attribute + match[3]
                if match[2] == b"data-ocr" else match[0], tag)
        patches.append((opening.start(), node.end, tag + escape(replacement).encode()))
    for start, end, replacement in sorted(patches, reverse=True):
        source = source[:start] + replacement + source[end:]
    if patches:
        try:
            expat.ParserCreate().Parse(source, True)
        except expat.ExpatError as error:
            raise ValueError(f"Text correction produced invalid SVG: {error}") from error
    return source


def repair_svg(source, image, reader=None, *, with_report=False, accept=()):
    canvas, nodes = text_nodes(source)
    report = {"checked": 0, "matched": 0, "edits": [], "suggestions": []}
    changes = {}
    found = set()
    if canvas is not None and nodes:
        report["checked"], matches, geometry = changes_from_views(image, canvas, nodes)
        report["matched"] = len(matches)
        changes = swap_changes(image, canvas, nodes, reader)
        for index, (candidate, box) in matches.items():
            node = nodes[index]
            if index in changes or candidate == " ".join(node.label.split()):
                continue
            edit = {"before": node.label, "after": candidate, "svg_anchor": [node.x, node.y],
                    "source_crop": [round(value) for value in box], "vision_text": candidate}
            if reader is None and abs(geometry[index][1]) <= 30 and is_digit_replacement(node.label, candidate):
                changes[index] = {**edit, "kind": "digit"}
                continue
            key = repr((index, node.x, node.y, node.transform, node.label, candidate))
            suggestion_id = hashlib.sha256(key.encode()).hexdigest()[:16]
            suggestion = {**edit, "id": suggestion_id}
            if suggestion_id in accept:
                found.add(suggestion_id)
                changes[index] = {**suggestion, "kind": "confirmed"}
            else:
                report["suggestions"].append(suggestion)
    if missing := set(accept) - found:
        raise ValueError(f"Text suggestions unavailable: {', '.join(sorted(missing))}")
    report["edits"] = list(changes.values())
    result = apply_changes(source, nodes, changes)
    return result, report if with_report else report["edits"]


def repair_image_svg(source, image_path, weights=None, *, with_report=False, accept=()):
    reader = None
    if weights is not None:
        from experiments.local_text import load_head

        reader = load_head(weights)
    return repair_svg(source, open_rgb(image_path), reader, with_report=with_report, accept=accept)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("svg", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review", action="store_true", help="Include suggested changes and source boxes in the JSON.")
    parser.add_argument("--accept", action="append", default=[], metavar="ID",
                        help="Apply a reviewed suggestion by ID. May be repeated.")
    parser.add_argument("--reader-weights", type=Path, help="Use the experimental CTC verifier for swap-only repair.")
    args = parser.parse_args()
    try:
        if sys.platform != "darwin":
            raise RuntimeError("This repair command uses Apple Vision and requires macOS.")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError(f"Output already exists: {args.output}")
        result, report = repair_image_svg(args.svg.read_bytes(), args.image, args.reader_weights,
                                          with_report=True, accept=args.accept)
        write_svg_bytes(result, args.output)
        print(json.dumps(report if args.review or args.accept else report["edits"], ensure_ascii=False, indent=2))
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
