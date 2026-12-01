# Unlimited SVG Text

Local SVG generation and short-label repair on Apple Silicon. The CLI runs Baidu’s official BF16 Unlimited-SVG checkpoint with MLX and uses Apple Vision to check existing editable labels against the original pixels.

[English release report](docs/release-report.md) · [Browser demo](docs/index.html) · [Downloadable samples](docs/examples/)

## Text repair before and after

![Original gene diagram beside the baseline and repaired SVG renders. The highlighted labels change from GAO3x1,2 to GA3Ox1,2 and from GAO2ox2 to GA2Oox2.](docs/assets/text-repair-comparison.png)

In this development example, **7 of 9 matching editable labels became 9 of 9**. Repair corrected two character swaps in place, and all 207 changed render pixels fell inside those two labels. [Original image](docs/examples/gene-regulation.jpg) · [Baseline SVG](docs/examples/gene-regulation-baseline.svg) · [Repaired SVG](docs/examples/gene-regulation-repaired.svg)

## Quick Start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) on macOS. The standalone repair script provisions Python 3.12 and prebuilt Apple Vision bindings automatically. The verified setup used an M5 Pro with 64 GiB of unified memory and macOS 27.0.1.

**Repair an existing SVG.** [Download the standalone repair.py](docs/downloads/v0.1.0/repair.py) and run it with the source image, existing SVG, and a new output path. It prints the edits as JSON and runs without downloading model weights.

```bash
uv run --no-build --script repair.py image.png existing.svg repaired.svg
```

To reproduce the report from the project checkout or source ZIP, use the included sample:

```bash
uv run --no-build --script experiments/text_repair.py docs/examples/gene-regulation.jpg docs/examples/gene-regulation-baseline.svg repaired.svg
```

**Run the full pipeline on Apple Silicon.** From the checkout or source ZIP, this generates the SVG and repairs labels in one command. The first run downloads and caches about 6.67 GB of official BF16 weights.

```bash
uv run --locked unlimited-svg docs/examples/gene-regulation.jpg --repair-text -o generated.svg
```

Use a new output filename for each run. Replace the sample path to convert your own PNG or JPEG. After caching the environment and checkpoint, use `uv run --offline --locked unlimited-svg input.png --offline --repair-text -o offline.svg`.

## What the repair changes

The repair checks existing horizontal, single-run SVG text labels that contain ASCII letters and digits. It uses label geometry to crop the source image and applies a unique, position-matched adjacent character swap. The resulting labels stay editable. If the OCR step fails during full conversion, the CLI saves the baseline SVG and reports the reason.

Generation defaults to greedy decoding. For photos, `--temperature 0.5 --seed 7` is available. Use `--progress` to see token counts during longer runs. The CLI reports decode speed, time to first token, and peak MLX memory.

## Source and license

The tool is MIT-licensed. The release uses the [pinned Baidu BF16 checkpoint](https://huggingface.co/baidu/Unlimited-SVG/tree/b75458ab68df9088cbb3ad64db7ea59ac6d062d6) and [MLX-VLM’s DeepSeek-OCR implementation](https://github.com/Blaizzy/mlx-vlm/tree/c745aa70655fdac34307a6b7471787bd5038a376). It preserves the official tokenizer and the 2048 × 2048 padded input with full causal attention. [Third-party notices and sample attribution](NOTICES.md)
