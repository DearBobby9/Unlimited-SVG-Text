# Unlimited SVG Text — Local SVG Generation and Short-Label Repair on Apple Silicon

Unlimited SVG Text turns images into editable SVGs on your Mac. It runs Baidu’s Unlimited-SVG locally with MLX and checks small labels against the source image. On the gene regulation diagram we used to develop the repair, the number of selected editable labels that matched the source went from **7 of 9 to 9 of 9**.

## Worked example — Two gene labels in context

The baseline SVG put both labels in the right places near the top of the diagram. In the pink label, it wrote `O3` where the source shows `3O`. In the purple label, it wrote `O2` where the source shows `2O`. The repair corrected both pairs in place. All **207 pixels** that differed between the baseline and repaired renders were inside the two marked label regions.

![The full gene regulation diagram shown as the original image, baseline SVG, and repaired SVG. Two numbered regions near the top are enlarged below. The pink label changes from GAO3x1,2 to GA3Ox1,2 and the purple label changes from GAO2ox2 to GA2Oox2.](assets/text-repair-comparison.png)

*Both renders start from a single generation with the official BF16 weights. Source image adapted from Figure 6 of [Li et al. (2022)](https://www.mdpi.com/1422-0067/23/14/7940), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## How text repair worked in v0.1.0

With `--repair-text` enabled, one MLX pass generates the SVG before the repair step starts. The standalone `repair.py` command starts from an existing SVG and its source image. Both paths filter for small, horizontal text of 3–14 characters containing both an ASCII letter and a digit. Apple Vision reads a crop of the source image at each eligible label’s position.

![Text repair workflow. Select small SVG labels, check source crops with Apple Vision, and apply a unique adjacent swap at the matching position.](assets/text-repair-workflow.png)

On the gene regulation diagram, Apple Vision checked 6 of the 26 text elements and the script corrected 2 labels.

For label 1, the repair step uses the crop to confirm the order and swaps the existing `O` and `3` in the SVG itself. The corrected `GA3Ox1,2` remains editable in the same position.

The repair applies a change when exactly one adjacent-swap candidate matches at the expected position and the Vision confidence is at least 0.8. In 45 additional image–SVG pairs covering 14 source images, all 72 eligible labels stayed as generated.

[Experiment log — Recovering an editable Chinese title from a manually selected path group](prototype-chinese-title.md)

## Real-image case studies

These cases show targeted manual edits to SVGs generated from gallery images. The road sign output misread three place names. The CAD output split two vertical tolerance labels. We transcribed the target text from the originals and edited the SVG labels. The rendering changes stayed inside the two shown regions. [Road photo](https://github.com/Unlimited-SVG/Unlimited-SVG.github.io/blob/bfb58154c253059689e1cf9da4a1c1829af93cd5/case-gallery/assets/30674b9c42d08596ad408cf3.jpg) · [CAD source](https://github.com/Unlimited-SVG/Unlimited-SVG.github.io/blob/bfb58154c253059689e1cf9da4a1c1829af93cd5/case-gallery/assets/664a0cbccf1f1ea7569de2e3.png)

![Real road-sign and CAD examples. The original crops, baseline SVGs, and targeted manual repairs show three corrected place names and the restored tolerances +0.015 and +0.010.](assets/text-repair-real-cases.png)

## Try it on your Mac

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the versioned script with your source image and existing SVG. The script uses prebuilt Apple Vision bindings. No Xcode or model weights required.

```bash
uv run --no-build --script https://github.com/DearBobby9/Unlimited-SVG-Text/releases/download/v0.1.0/repair.py image.png existing.svg repaired.svg
```

Open `docs/index.html` from the checkout or source ZIP to try the interactive example locally.

### Generate a new SVG

On a Mac mini with M5 Pro and 64 GiB of unified memory, the runner loading Baidu’s official BF16 checkpoint rendered all nine gallery inputs at a median decode rate of **105.9 tokens/s** and a peak MLX memory use of **13.16 GiB**. In separate single-image runs, the short sample decoded at **193.7 tokens/s**, and the Shanghai skyline generated **15,761 tokens** at **145.5 tokens/s**. [Case list and timings](https://huggingface.co/Bobby99/Unlimited-SVG-MLX-BF16/blob/main/benchmarks.json)

With `uv` installed, run this from the project checkout or extracted release on Apple Silicon:

```bash
uv run --locked unlimited-svg docs/examples/gene-regulation.jpg --repair-text -o generated.svg
```

The first run caches about 6.67 GB of official BF16 weights. Subsequent runs can use the local cache. To reproduce just the two repairs using the supplied baseline, run the standalone script on macOS:

```bash
uv run --no-build --script experiments/text_repair.py docs/examples/gene-regulation.jpg docs/examples/gene-regulation-baseline.svg repaired.svg
```

[Source image](examples/gene-regulation.jpg) · [Baseline SVG](examples/gene-regulation-baseline.svg) · [Repaired SVG](examples/gene-regulation-repaired.svg)
