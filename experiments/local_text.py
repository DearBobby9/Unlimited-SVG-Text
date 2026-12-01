"""A trainable MLX reader and box refiner for proposed text regions."""

import argparse
import json
import string
import sys
from functools import lru_cache, partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from experiments.text_repair import MAX_LABEL
from unlimited_svg import IMAGE_SIZE, MAX_NEW_TOKENS, open_rgb, write_svg, write_svg_bytes


# CTC reserves zero for the blank. The remaining IDs distinguish case.
ALPHABET = string.ascii_letters + string.digits + " ,.-+/:()±"
CHAR_IDS = {char: index for index, char in enumerate(ALPHABET, 1)}
HEIGHT, WIDTH = 32, 160
FONTS = Path("/System/Library/Fonts/Supplemental")
TRAIN_FONTS = (
    "Arial.ttf", "Arial Bold.ttf", "Arial Narrow.ttf", "Times New Roman.ttf",
    "Times New Roman Bold.ttf", "Tahoma.ttf", "Courier New.ttf",
)
VALIDATION_FONTS = ("Verdana.ttf", "Courier New Bold.ttf")


class LocalTextHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=(2, 1), padding=1), nn.SiLU(),
        )
        self.context = nn.Sequential(
            nn.Linear(4 * 64, 96), nn.SiLU(),
            nn.Conv1d(96, 96, 5, padding=2), nn.SiLU(),
            nn.Conv1d(96, 96, 5, padding=2), nn.SiLU(),
        )
        self.characters = nn.Linear(96, len(ALPHABET) + 1)
        self.bounds = nn.Linear((WIDTH // 4) * 4 * 64, 4)

    def __call__(self, pixels):
        features = self.features(pixels)
        columns = features.transpose(0, 2, 1, 3).reshape(pixels.shape[0], WIDTH // 4, -1)
        context = self.context(columns)
        return self.characters(context), mx.sigmoid(self.bounds(columns.flatten(1)))

    def read(self, image, regions):
        crops, projections = zip(*(prepare_crop(image, region) for region in regions))
        logits, boxes = self(mx.array(np.stack(crops)))
        ids = np.asarray(logits.argmax(axis=-1))
        detected = []
        for frame_ids, box, region, project in zip(ids, np.asarray(boxes), regions, projections):
            text = decode(frame_ids)
            if not text:
                continue
            x0, y0, x1, y1 = region
            left, top = project(box[0] * WIDTH, box[1] * HEIGHT)
            right, bottom = project(box[2] * WIDTH, box[3] * HEIGHT)
            refined = [
                round(max(x0, left)), round(max(y0, top)),
                round(min(x1, right)), round(min(y1, bottom)),
            ]
            if refined[0] < refined[2] and refined[1] < refined[3]:
                detected.append({"text": text, "box": refined, "region": region})
        return detected


def prepare_crop(image, region):
    x0, y0, x1, y1 = region
    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
        raise ValueError(f"Region must be inside the oriented image: {region}")
    crop = image.crop(region).convert("L")
    scale = min(WIDTH / crop.width, HEIGHT / crop.height)
    size = max(1, round(crop.width * scale)), max(1, round(crop.height * scale))
    fitted = crop.resize(size, Image.Resampling.BICUBIC)
    patch = Image.new("L", (WIDTH, HEIGHT), 255)
    top = (HEIGHT - fitted.height) // 2
    patch.paste(fitted, (0, top))
    pixels = (255 - np.asarray(patch, dtype=np.float32))[..., None] / 255
    scale_x, scale_y = fitted.width / crop.width, fitted.height / crop.height

    def project(x, y):
        return x0 + x / scale_x, y0 + (y - top) / scale_y

    return pixels, project


def decode(frame_ids):
    previous = 0
    characters = []
    for char_id in frame_ids:
        if char_id and char_id != previous:
            characters.append(ALPHABET[char_id - 1])
        previous = char_id
    return "".join(characters)


def ctc_losses(logits, targets, lengths):
    """Sum all left-to-right alignments of feature columns to a label."""
    batch = logits.shape[0]
    blank = mx.zeros_like(targets)
    interleaved = mx.stack((blank, targets), axis=-1).reshape(batch, -1)
    states = mx.concatenate((interleaved, blank[:, :1]), axis=1)
    rows = mx.arange(batch)[:, None]
    dead = -1e4
    first_blank = mx.full((batch, 1), dead)
    before = mx.concatenate((mx.zeros((batch, 1)), mx.full((batch, states.shape[1] - 1), dead)), axis=1)
    skip = (states[:, 2:] != 0) & (states[:, 2:] != states[:, :-2])
    scoring = nn.log_softmax(logits, axis=-1)
    for frame in range(logits.shape[1]):
        advance = mx.concatenate((first_blank, before[:, :-1]), axis=1)
        leap = mx.concatenate((first_blank, first_blank, mx.where(skip, before[:, :-2], dead)), axis=1)
        before = mx.logaddexp(mx.logaddexp(before, advance), leap) + scoring[:, frame, :][rows, states]
    last = before[mx.arange(batch), 2 * lengths]
    previous = before[mx.arange(batch), 2 * lengths - 1]
    return -mx.logaddexp(last, previous)


def ctc_loss(logits, targets, lengths):
    return ctc_losses(logits, targets, lengths).mean()


@lru_cache(maxsize=512)
def font_at(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


def synthetic(rng, fonts):
    # Oversample easily confused glyphs without using evaluation labels.
    pool = ALPHABET + "Oo0Oo0Oo0Ii1lSs5x2.,"
    text = "".join(rng.choice(list(pool), size=rng.integers(2, MAX_LABEL + 1))).strip() or "0O"
    font = font_at(str(rng.choice(fonts)), int(rng.integers(11, 26)))
    left, top, right, bottom = font.getbbox(text)
    margins = rng.integers(2, 12, size=4)
    if rng.random() < 0.5:
        margins += rng.integers(2, 10, size=4)
    x0, y0 = int(margins[0]), int(margins[1])
    x1, y1 = x0 + right - left, y0 + bottom - top
    canvas = Image.new("L", (x1 + int(margins[2]), y1 + int(margins[3])), int(rng.integers(211, 256)))
    draw = ImageDraw.Draw(canvas)
    if rng.random() < 0.5:
        draw.ellipse((0, max(0, y0 - 4), canvas.width, min(canvas.height, y1 + 5)), fill=int(rng.integers(135, 226)))
    draw.text((x0 - left, y0 - top), text, font=font, fill=int(rng.integers(0, 65)))
    if rng.random() < 0.35:
        # Add nearby strokes while keeping them away from the target glyphs.
        x = int(rng.integers(canvas.width))
        draw.line((x, canvas.height, x + 5, y1 + 2), fill=int(rng.integers(50, 150)), width=1)
    if rng.random() < 0.5:
        blur = float(rng.uniform(0.2, 0.7))
        canvas = canvas.filter(ImageFilter.GaussianBlur(blur))
        noise = rng.normal(0, rng.uniform(1, 7), (canvas.height, canvas.width))
        canvas = Image.fromarray(np.clip(np.asarray(canvas) + noise, 0, 255).astype(np.uint8))

    pixels, project = prepare_crop(canvas, (0, 0, canvas.width, canvas.height))
    ox, oy = project(0, 0)
    rx, ry = project(WIDTH, HEIGHT)
    box = [(x0 - ox) / (rx - ox), (y0 - oy) / (ry - oy),
           (x1 - ox) / (rx - ox), (y1 - oy) / (ry - oy)]
    ids = [CHAR_IDS[char] for char in text]
    # The renderer gives approximate glyph centers for an auxiliary frame loss.
    # CTC still learns alternate alignments, including repeated characters.
    frames = [0] * (WIDTH // 4)
    for index, char_id in enumerate(ids):
        end = font.getlength(text[:index + 1])
        center = x0 - left + end - font.getlength(text[index]) / 2
        frame = int((center - ox) * WIDTH / (rx - ox) / 4)
        frames[min(max(frame, 0), len(frames) - 1)] = char_id
    return pixels, ids + [0] * (MAX_LABEL - len(ids)), len(ids), box, frames, text


def batches(rng, fonts, size):
    while True:
        pixels, labels, lengths, boxes, frames, texts = zip(*(synthetic(rng, fonts) for _ in range(size)))
        yield mx.array(np.stack(pixels)), mx.array(labels), mx.array(lengths), mx.array(boxes), mx.array(frames), texts


def train(args):
    mx.random.seed(args.seed)
    model = LocalTextHead()
    optimizer = optim.AdamW(0.001)
    optimizer.init(model.trainable_parameters())

    def loss(model, pixels, labels, lengths, boxes, frames):
        logits, predicted_boxes = model(pixels)
        frame_loss = nn.losses.cross_entropy(logits, frames, reduction="none")
        weights = mx.where(frames == 0, 0.15, 1.0)
        alignment = (frame_loss * weights).sum() / weights.sum()
        return ctc_loss(logits, labels, lengths) / WIDTH * 4 + alignment + 5 * mx.abs(predicted_boxes - boxes).mean()

    loss_and_grad = nn.value_and_grad(model, loss)
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(pixels, labels, lengths, boxes, frames):
        value, grads = loss_and_grad(model, pixels, labels, lengths, boxes, frames)
        optimizer.update(model, grads)
        return value

    training = batches(np.random.default_rng(args.seed), TRAIN_FONTS, args.batch_size)
    for iteration in range(1, args.steps + 1):
        *data, _ = next(training)
        value = step(*data)
        mx.eval(value, state)
        if iteration == 1 or iteration % 100 == 0 or iteration == args.steps:
            print(f"step {iteration}: loss {value.item():.4f}", flush=True)

    validation = batches(np.random.default_rng(args.seed + 1), VALIDATION_FONTS, 256)
    pixels, _, _, boxes, _, actual = next(validation)
    logits, predicted = model(pixels)
    predictions = [decode(ids) for ids in np.asarray(logits.argmax(axis=-1))]
    overlap_start = mx.maximum(predicted[:, :2], boxes[:, :2])
    overlap_end = mx.minimum(predicted[:, 2:], boxes[:, 2:])
    intersection = mx.maximum(overlap_end - overlap_start, 0).prod(axis=-1)
    predicted_area = mx.maximum(predicted[:, 2:] - predicted[:, :2], 0).prod(axis=-1)
    target_area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=-1)
    union = predicted_area + target_area - intersection
    result = {
        "steps": args.steps,
        "exact": sum(a == b for a, b in zip(actual, predictions)),
        "total": len(actual),
        "mean_box_iou": (intersection / union).mean().item(),
    }
    model.save_weights(str(args.weights))
    print(json.dumps(result), flush=True)


def load_head(weights):
    head = LocalTextHead()
    head.load_weights(str(weights), strict=True)
    head.eval()
    return head


def read_regions(path):
    regions = json.loads(path.read_text())
    if not isinstance(regions, list) or not regions or any(
        not isinstance(box, list) or len(box) != 4 or any(type(coord) is not int for coord in box)
        for box in regions
    ):
        raise ValueError("Regions must be a nonempty JSON array of integer [left, top, right, bottom] boxes.")
    return regions


def conditioning_text(image, detections):
    if not detections:
        return ""
    scaled = ImageOps.contain(image, (IMAGE_SIZE, IMAGE_SIZE)).size
    left = round((IMAGE_SIZE - scaled[0]) * 0.5)
    top = round((IMAGE_SIZE - scaled[1]) * 0.5)
    labels = []
    for detection in detections:
        x0, y0, x1, y1 = detection["box"]
        x = ((x0 + x1) / 2 * scaled[0] / image.width + left) * (1024 / IMAGE_SIZE)
        y = ((y0 + y1) / 2 * scaled[1] / image.height + top) * (1024 / IMAGE_SIZE)
        labels.append([round(x), round(y), detection["text"]])
    payload = json.dumps(labels, ensure_ascii=False)
    return f" Image labels [x, y, exact text] on a 1024-pixel canvas: {payload}. Copy label text verbatim."


def generate(args):
    regions = read_regions(args.regions)
    model = load_head(args.weights)

    def text_reader(image):
        detections = model.read(image, regions)
        print(json.dumps(detections, ensure_ascii=False), file=sys.stderr, flush=True)
        return conditioning_text(image, detections)

    if args.output.exists() or args.output.is_symlink():
        raise ValueError(f"Output already exists: {args.output}")
    write_svg(args, args.output, text_reader=text_reader)
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("weights", type=Path)
    training.add_argument("--steps", type=int, default=6000)
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--seed", type=int, default=42)
    reading = commands.add_parser("read")
    reading.add_argument("weights", type=Path)
    reading.add_argument("image", type=Path)
    reading.add_argument("regions", type=Path)
    repair = commands.add_parser("repair", help="Repair adjacent character swaps in an existing SVG.")
    repair.add_argument("weights", type=Path)
    repair.add_argument("image", type=Path)
    repair.add_argument("svg", type=Path)
    repair.add_argument("output", type=Path)
    generation = commands.add_parser("generate")
    generation.add_argument("weights", type=Path)
    generation.add_argument("image", type=Path)
    generation.add_argument("regions", type=Path)
    generation.add_argument("output", type=Path)
    generation.add_argument("--model-dir", type=Path)
    generation.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS)
    generation.set_defaults(offline=True, temperature=0.0, seed=None, progress=False)
    args = parser.parse_args()
    try:
        if args.command == "train":
            if args.steps < 1 or args.batch_size < 1:
                parser.error("Steps and batch size must be positive.")
            if args.weights.suffix != ".safetensors" or args.weights.exists() or args.weights.is_symlink():
                parser.error("Choose a new .safetensors weight file.")
            train(args)
        elif args.command == "generate":
            if not 1 <= args.max_tokens <= MAX_NEW_TOKENS:
                parser.error(f"Generation limit must be between 1 and {MAX_NEW_TOKENS}.")
            generate(args)
        elif args.command == "repair":
            from experiments.text_repair import repair_image_svg

            if args.output.exists() or args.output.is_symlink():
                raise ValueError(f"Output already exists: {args.output}")
            result, edits = repair_image_svg(args.svg.read_bytes(), args.image, args.weights)
            write_svg_bytes(result, args.output)
            print(json.dumps(edits, ensure_ascii=False, indent=2))
        else:
            detections = load_head(args.weights).read(open_rgb(args.image), read_regions(args.regions))
            print(json.dumps(detections, ensure_ascii=False, indent=2))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"local text: {error}\n")


if __name__ == "__main__":
    main()
