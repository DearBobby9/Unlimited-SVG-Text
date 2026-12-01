# Unlimited-SVG Text Enhancement · MLX BF16

A diagram can look right even when a gene name or dimension has been misread. Unlimited SVG Text runs Baidu’s image-to-SVG model on Apple Silicon and checks small labels against the original image. Corrections stay in place as editable SVG text.

[![Hugging Face · MLX BF16](https://img.shields.io/badge/Hugging_Face-%F0%9F%A4%97_MLX_BF16-FFD21E)](https://huggingface.co/Bobby99/Unlimited-SVG-MLX-BF16)

## Text repair before and after

![Original gene diagram beside the baseline and repaired SVG renders. The highlighted labels change from GAO3x1,2 to GA3Ox1,2 and from GAO2ox2 to GA2Oox2.](docs/assets/text-repair-comparison.png)

The center SVG is the model output. On the right, `repair.py` corrects two character swaps in place. On this development diagram, **7 of 9 selected editable labels** matched the source before repair and **9 of 9** matched after. All **207 changed pixels** fell inside the two repaired labels. [Original image](docs/examples/gene-regulation.jpg) · [Baseline SVG](docs/examples/gene-regulation-baseline.svg) · [Repaired SVG](docs/examples/gene-regulation-repaired.svg)

![How text repair works. The draft SVG supplies the label coordinates, Apple Vision checks the matching crop from the original image, and the repair updates the editable label in place.](docs/assets/text-repair-workflow.png)

## Quick Start

**Repair an existing SVG.** Install [uv](https://docs.astral.sh/uv/getting-started/installation/) on macOS and run the versioned script with your original image and SVG. It uses prebuilt Apple Vision bindings and prints the edits as JSON. No Xcode or model weights required.

```bash
uv run --no-build --script https://github.com/DearBobby9/Unlimited-SVG-Text/releases/download/v0.1.0/repair.py image.png existing.svg repaired.svg
```

To reproduce the report from the project checkout or source ZIP, use the included sample:

```bash
uv run --no-build --script experiments/text_repair.py docs/examples/gene-regulation.jpg docs/examples/gene-regulation-baseline.svg repaired.svg
```

**Generate and repair on Apple Silicon.** Run this from the checkout or source ZIP. It generates an SVG with Baidu’s official BF16 weights and checks its labels in one command. The first run caches about 6.67 GB of weights.

```bash
uv run --locked unlimited-svg docs/examples/gene-regulation.jpg --repair-text -o generated.svg
```

Use a new output filename for each run. Replace the sample path to convert your own PNG or JPEG. After caching the environment and checkpoint, use `uv run --offline --locked unlimited-svg input.png --offline --repair-text -o offline.svg`.

For the repacked MLX checkpoint, use the CLI bundled in the [Hugging Face repository](https://huggingface.co/Bobby99/Unlimited-SVG-MLX-BF16).

## What the repair changes

The repair checks existing horizontal, single-run SVG text labels that contain ASCII letters and digits. It uses label geometry to crop the source image, reads the crop with Apple Vision, and applies a unique, position-matched adjacent character swap. The resulting labels stay editable. If the OCR step fails during full conversion, the CLI saves the baseline SVG and reports the reason.

Generation defaults to greedy decoding. For photos, `--temperature 0.5 --seed 7` is available. Use `--progress` to see token counts during longer runs. The CLI reports decode speed, time to first token, and peak MLX memory.

[English release report](docs/release-report.md) · [Downloadable samples](docs/examples/)

## Source and license

The tool is MIT-licensed. The release uses the [pinned Baidu BF16 checkpoint](https://huggingface.co/baidu/Unlimited-SVG/tree/b75458ab68df9088cbb3ad64db7ea59ac6d062d6) and [MLX-VLM’s DeepSeek-OCR implementation](https://github.com/Blaizzy/mlx-vlm/tree/c745aa70655fdac34307a6b7471787bd5038a376). It preserves the official tokenizer and the 2048 × 2048 padded input with full causal attention. [Third-party notices and sample attribution](NOTICES.md)
