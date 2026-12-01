# Prototype — Recovering an editable Chinese title

`cjyhjy` published a sample titled `图像与向量` and its MLX BF16 SVG. The model drew the Chinese characters as paths, and the author’s OCR readback of the rendered result was `图与量`. [Author’s benchmark](https://github.com/cjyhjy/unlimited-svg-apple-silicon/blob/c714957eedf747a102cc04218ec86fb3ff894479/BENCHMARK.md#渲染文字回读) · [Published SVG](https://github.com/cjyhjy/unlimited-svg-apple-silicon/blob/c714957eedf747a102cc04218ec86fb3ff894479/benchmarks/outputs/mlx-bf16/text.svg)

We manually selected the title’s path group, read the original image with Vision, and wrote the five characters back as one editable SVG text element. We verified editability by changing a single character and rendering it again. Pixels outside the title matched the published SVG’s render. This experiment uses a separate prototype from the adjacent-swap CLI.

![Three matching crops show the original Chinese title, the published rendering with distorted glyph outlines, and the restored editable title.](assets/chinese-title-recovery.png)

[Back to the release report](release-report.md)
