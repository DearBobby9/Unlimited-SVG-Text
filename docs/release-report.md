# Unlimited SVG Text — Local SVG Generation and Short-Label Repair on Apple Silicon

Unlimited SVG Text turns images into editable SVGs on your Mac. It runs Baidu’s Unlimited-SVG locally with MLX and checks small labels against the source image. On the gene regulation diagram we used to develop the repair, the number of selected editable labels that matched the source went from **7 of 9 to 9 of 9**.

## Worked example — Two gene labels in context

The baseline SVG put both labels in the right places near the top of the diagram. In the pink label, it wrote `O3` where the source shows `3O`. In the purple label, it wrote `O2` where the source shows `2O`. The repair corrected both pairs in place. All **207 pixels** that differed between the baseline and repaired renders were inside the two marked label regions.

![The full gene regulation diagram shown as the original image, baseline SVG, and repaired SVG. Two numbered regions near the top are enlarged below. The pink label changes from GAO3x1,2 to GA3Ox1,2 and the purple label changes from GAO2ox2 to GA2Oox2.](assets/text-repair-comparison.png)

*Both renders start from a single generation with the official BF16 weights. Source image adapted from Figure 6 of [Li et al. (2022)](https://www.mdpi.com/1422-0067/23/14/7940), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## How text repair works

One MLX pass generates the SVG. The repair step uses the SVG’s label coordinates to crop the matching region of the original image. Apple Vision reads that crop, and the repair step uses the reading to check whether a single adjacent swap can correct the SVG label.

![Workflow for label 1. The draft SVG supplies the label coordinates. Apple Vision checks the corresponding crop of the source image. The repair step swaps O and 3 in the draft SVG label GAO3x1,2, yielding GA3Ox1,2.](assets/text-repair-workflow.png)

For label 1, the repair step uses the crop to confirm the order and swaps the existing `O` and `3` in the SVG itself. The corrected `GA3Ox1,2` remains editable in the same position.

The first version covers adjacent character swaps in existing horizontal labels that contain ASCII letters and digits. The repair rule requires a unique match at the expected position. This keeps the edits local and leaves missing labels and text drawn as paths to separate methods.

[Experiment log — Recovering an editable Chinese title from a manually selected path group](prototype-chinese-title.md)

## Try it on your Mac

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, [download repair.py](downloads/v0.1.0/repair.py) and run it with your source image and existing SVG. The script uses prebuilt Apple Vision bindings and needs neither Xcode nor model weights.

```bash
uv run --no-build --script repair.py image.png existing.svg repaired.svg
```

[Open Quick Start](index.html#quick-start) for the browser version and sample downloads.

### Generate a new SVG

On an M5 Pro with 64 GiB of memory, the official short sample decoded at **193.7 tokens/s**. A Shanghai skyline sample generated **15,761 tokens** at **145.5 tokens/s** and produced a renderable SVG. These figures measure model decoding.

With `uv` installed, run this from the project checkout or extracted release on Apple Silicon:

```bash
uv run --locked unlimited-svg docs/examples/gene-regulation.jpg --repair-text -o generated.svg
```

The first run caches about 6.67 GB of official BF16 weights. Subsequent runs can use the local cache. To reproduce just the two repairs using the supplied baseline, run the standalone script on macOS:

```bash
uv run --no-build --script experiments/text_repair.py docs/examples/gene-regulation.jpg docs/examples/gene-regulation-baseline.svg repaired.svg
```

[Open the browser demo](index.html) · [Source image](examples/gene-regulation.jpg) · [Baseline SVG](examples/gene-regulation-baseline.svg) · [Repaired SVG](examples/gene-regulation-repaired.svg)
