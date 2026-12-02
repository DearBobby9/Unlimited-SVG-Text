import argparse
import json
import math
import re
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from mlx_vlm.generate import generate_step, generation_stream, wired_limit
from mlx_vlm.models.base import InputEmbeddingsFeatures
from mlx_vlm.models.cache import make_prompt_cache
from mlx_vlm.models.deepseekocr.config import ModelConfig
from mlx_vlm.models.deepseekocr.deepseekocr import Model
from mlx_vlm.models.deepseekocr.language import DeepseekV2MoE
from PIL import Image, ImageOps
from tokenizers import Tokenizer

from experiments.text_repair import open_rgb, write_svg_bytes


MODEL_ID = "baidu/Unlimited-SVG"
MODEL_REVISION = "b75458ab68df9088cbb3ad64db7ea59ac6d062d6"
WEIGHT_FILE = "model-00001-of-000001.safetensors"
IMAGE_SIZE = 2048
# 32×32 projected features, one token per row end, and a view separator.
IMAGE_GRID = IMAGE_SIZE // 64
IMAGE_SLOTS = IMAGE_GRID * (IMAGE_GRID + 1) + 1
MAX_NEW_TOKENS = 30_000


class SVGMoE(DeepseekV2MoE):
    """Evaluate routing and expert reduction in FP32."""

    def __call__(self, x):
        indices, scores = self.gate(x.astype(mx.float32))
        experts = self.switch_mlp(x, indices)
        combined = (experts.astype(scores.dtype) * scores[..., None]).sum(axis=-2)
        return combined.astype(x.dtype) + self.shared_experts(x)


class SVGModel(Model):
    """Single global view using the MLX-VLM DeepSeek-OCR backbone."""

    def get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
        if pixel_values is None:
            return super().get_input_embeddings(input_ids, **kwargs)

        sam = self.sam_model(pixel_values)
        clip = self.vision_model(pixel_values, patch_embeds=sam)
        projected = self.projector(
            mx.concatenate((clip[:, 1:], sam.flatten(start_axis=1, end_axis=2)), axis=-1)
        )
        width = projected.shape[-1]
        grid = projected.reshape(IMAGE_GRID, IMAGE_GRID, width)
        newlines = mx.broadcast_to(self.image_newline, (IMAGE_GRID, 1, width))
        rows = mx.concatenate((grid, newlines), axis=1).reshape(-1, width)
        image_features = mx.concatenate((rows, self.view_separator[None, :]), axis=0)

        text = self.language_model.model.embed_tokens(input_ids)
        embeddings = mx.concatenate(
            (text[:, :1], image_features[None, :], text[:, 1 + IMAGE_SLOTS :]), axis=1
        )
        return InputEmbeddingsFeatures(inputs_embeds=embeddings)


def encode_image(rgb):
    padded = ImageOps.pad(
        rgb,
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BICUBIC,
        color=(127, 127, 127),
    )
    pixels = np.asarray(padded, dtype=np.float32) / 255.0
    return mx.array(((pixels - 0.5) / 0.5)[None, ...]).astype(mx.bfloat16)


def prepare_image(path):
    return encode_image(open_rgb(path))


def load_model(path, offline):
    if path is None:
        path = Path(
            snapshot_download(
                MODEL_ID,
                revision=MODEL_REVISION,
                allow_patterns=["config.json", "tokenizer.json", WEIGHT_FILE],
                local_files_only=offline,
                token=False,
            )
        )

    raw = json.loads((path / "config.json").read_text())
    if "UnlimitedSVGForCausalLM" not in raw.get("architectures", []):
        raise ValueError("The model directory must contain an Unlimited-SVG checkpoint.")

    raw["model_type"] = "deepseekocr"
    clip = raw["vision_config"]["width"]["clip-l-14-224"]
    raw["vision_config"].update(
        width=clip["width"],
        hidden_size=clip["width"],
        layers=clip["layers"],
        num_attention_heads=clip["heads"],
        layer_norm_eps=1e-5,
    )
    bos_id, eos_id = raw["bos_token_id"], raw["eos_token_id"]
    config = ModelConfig.from_dict(raw)
    model = SVGModel(config)
    for layer in model.language_model.layers:
        if isinstance(layer.mlp, DeepseekV2MoE):
            layer.mlp = SVGMoE(config.text_config)

    weights = model.sanitize(mx.load(str(path / WEIGHT_FILE)))
    weights = model.vision_model.sanitize(weights)
    weights = model.language_model.sanitize(weights)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    return model, tokenizer, bos_id, eos_id


def prompt_ids(tokenizer, bos_id, local_text=""):
    image_id = tokenizer.token_to_id("<image>")
    if image_id is None:
        raise ValueError("The model tokenizer is missing its <image> token.")
    suffix = tokenizer.encode(local_text + " SVG:", add_special_tokens=False).ids
    return [bos_id, *([image_id] * IMAGE_SLOTS), *suffix]


def extract_svg(text):
    start = re.search(r"<svg(?=[\s/>])", text)
    if start is None:
        raise ValueError("The model did not generate an SVG.")

    parser = ElementTree.XMLPullParser(("start", "end"))
    root = None
    offset = start.start()
    try:
        for close in re.finditer(r"</svg\s*>|/>", text[start.end() :]):
            end = start.end() + close.end()
            parser.feed(text[offset:end])
            offset = end
            for event, element in parser.read_events():
                if root is None and event == "start":
                    root = element
                    if root.tag not in {"svg", "{http://www.w3.org/2000/svg}svg"}:
                        raise ValueError("The generated XML root is not SVG.")
                elif event == "end" and element is root:
                    parser.close()
                    return text[start.start() : end]
    except ElementTree.ParseError as error:
        raise ValueError(f"The generated SVG is malformed: {error}") from error

    raise ValueError("The model did not generate a complete SVG.")


def convert(args, *, text_reader=None):
    image = open_rgb(args.image)
    pixels = encode_image(image)
    model, tokenizer, bos_id, eos_id = load_model(args.model_dir, args.offline)
    local_text = ""
    if text_reader is not None:
        local_text = text_reader(image)
    ids = prompt_ids(tokenizer, bos_id, local_text)
    context_limit = model.config.text_config.max_position_embeddings
    if len(ids) + args.max_tokens > context_limit:
        raise ValueError(f"Prompt and generation limit exceed the {context_limit}-token context.")

    mx.reset_peak_memory()
    cache = make_prompt_cache(model.language_model)
    started = perf_counter()
    generated = []
    first_token_at = None
    stop = "token limit"
    tokens = generate_step(
        mx.array([ids]),
        model,
        pixel_values=pixels,
        mask=None,
        prompt_cache=cache,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        seed=args.seed,
    )
    with wired_limit(model, [generation_stream]), closing(tokens):
        for token_id, _ in tokens:
            if first_token_at is None:
                first_token_at = perf_counter()
            if token_id == eos_id:
                stop = "EOS"
                break
            generated.append(token_id)
            if args.progress and len(generated) % 1000 == 0:
                print(f"Generated {len(generated):,} tokens", file=sys.stderr, flush=True)
        finished = perf_counter()

    if first_token_at is not None:
        seconds = max(finished - first_token_at, 1e-9)
        decode_tokens = max(len(generated) - (stop != "EOS"), 0)
        print(
            f"{len(generated):,} tokens ({stop}), {decode_tokens / seconds:.1f} tok/s decode, "
            f"{first_token_at - started:.2f} s to first token, "
            f"{mx.get_peak_memory() / 2**30:.2f} GiB MLX peak, "
            f"{type(cache[0]).__name__} retained {cache[0].state[0].shape[2]:,} positions",
            file=sys.stderr,
        )
    return extract_svg(tokenizer.decode(generated, skip_special_tokens=True))


def write_svg(args, destination, *, text_reader=None, repair_text=False, repair_weights=None):
    content = (convert(args, text_reader=text_reader) + "\n").encode("utf-8")
    if repair_text or repair_weights is not None:
        try:
            from experiments.text_repair import repair_image_svg

            content, review = repair_image_svg(content, args.image, repair_weights, with_report=True)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            print(f"Text repair skipped: {error}. Saving baseline SVG.", file=sys.stderr, flush=True)
        else:
            print(f"Text repair: {json.dumps(review, ensure_ascii=False)}", file=sys.stderr, flush=True)
    write_svg_bytes(content, destination)


def main():
    parser = argparse.ArgumentParser(description="Convert a local image to SVG using Unlimited-SVG on Apple Silicon.")
    parser.add_argument("image", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="New SVG file. Defaults to the image path with an .svg suffix.")
    parser.add_argument("--model-dir", type=Path, help="Use an existing official Unlimited-SVG model snapshot.")
    parser.add_argument("--offline", action="store_true", help="Use the local model cache without network requests.")
    parser.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, help="Optional random seed for nonzero temperature.")
    parser.add_argument("--progress", action="store_true", help="Report every 1,000 generated tokens.")
    parser.add_argument("--repair-text", action="store_true",
                        help="Check editable SVG labels with Apple Vision, apply supported fixes, and report suggestions.")
    parser.add_argument("--repair-reader-weights", type=Path, metavar="READER_WEIGHTS",
                        help="Enable text repair with additional experimental MLX verification.")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= MAX_NEW_TOKENS:
        parser.error(f"--max-tokens must be between 1 and {MAX_NEW_TOKENS:,}.")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative.")
    if not args.image.is_file():
        parser.error(f"Input is not a regular file: {args.image}")
    if args.repair_reader_weights is not None and not args.repair_reader_weights.is_file():
        parser.error("Text reader weights must be an existing file.")
    destination = args.output or args.image.with_suffix(".svg")
    if destination.exists() or destination.is_symlink():
        parser.error(f"Output already exists: {destination}")
    if not destination.parent.is_dir():
        parser.error(f"Output directory does not exist: {destination.parent}")
    try:
        write_svg(args, destination, repair_text=args.repair_text, repair_weights=args.repair_reader_weights)
    except (HfHubHTTPError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"unlimited-svg: {error}\n")
    print(destination)


if __name__ == "__main__":
    main()
