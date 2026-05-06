# forged-carbon-vectorizer

Production-oriented Python/OpenCV tool for converting scanned forged carbon texture images into editable SVG artwork for pad-print cliché development.

v1 is a semi-automatic artwork generator. It is not a perfect physical fiber vectorizer and it does not use generative AI. The goal is to reduce manual tracing by producing practical base artwork: simplified chip silhouettes, tonal separation, and direction-based fiber hatching.

## Project structure

```text
forged-carbon-vectorizer/
  input/
    forged_carbon_scan.png
  output/
  src/
    forged_carbon_vectorizer.py
  illustrator/
    forged_carbon_vectorizer.jsx
  requirements.txt
  README.md
```

## Setup

```bash
cd /Users/ttobone/MySecondBrain/Projects/forged-carbon-vectorizer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Python CLI usage

```bash
python3 src/forged_carbon_vectorizer.py \
  --input input/forged_carbon_scan.png \
  --output-dir output \
  --debug
```

Required outputs:

- `output/01_clean_grayscale.png`
- `output/02_segmented_chips.png`
- `output/03_chip_boundaries.svg`
- `output/04_fiber_hatching.svg`
- `output/05_combined_artwork.svg`
- `output/report.json`

Debug outputs when `--debug` is enabled:

- `output/debug_contours.png`
- `output/debug_orientation_vectors.png`
- `output/debug_rejected_regions.png`
- `output/debug_hatching_preview.png`

## CLI parameters

- `--input`: input scan image path.
- `--output-dir`: output folder.
- `--min-area`: removes regions smaller than this pixel area. Increase it to suppress tiny fragments.
- `--line-spacing`: distance between hatching lines. Increase it to reduce hatching density.
- `--line-width`: SVG hatching stroke width.
- `--tone-levels`: tone groups, 2 to 4. Default is 3.
- `--simplify`: contour simplification amount. Increase it to reduce jagged contours and anchor points.
- `--max-chips`: keeps only the largest accepted chips so Illustrator stays responsive.
- `--max-paths`: stops hatching before path count becomes excessive.
- `--min-line-length`: removes tiny hatch segments.
- `--debug`: writes extra preview images.
- `--orientation-method`: `structure-tensor`, `pca`, or `auto`.
- `--segmentation-mode`: `adaptive`, `edges`, or `watershed`. Default is `edges`, which treats strong gradients as chip boundaries and is usually better for forged carbon scans than plain thresholding.
- `--invert`: invert grayscale before segmentation.
- `--scale`: resize image before processing and SVG export.
- `--hatch-curve`: bends fiber hatching slightly. `0` is straight; default `0.38` gives a visible but still controlled forged-carbon curve.
- `--hatch-curve-frequency`: controls how often the hatch curves along each chip.

Recommended starting point:

```bash
python3 src/forged_carbon_vectorizer.py \
  --input input/forged_carbon_scan.png \
  --output-dir output \
  --tone-levels 3 \
  --min-area 100 \
  --line-spacing 6 \
  --line-width 0.3 \
  --simplify 2.0 \
  --min-line-length 4 \
  --max-chips 300 \
  --max-paths 5000 \
  --hatch-curve 0.38 \
  --segmentation-mode edges \
  --debug
```

## Illustrator JSX usage

1. Open Adobe Illustrator.
2. Choose `File > Scripts > Other Script...`.
3. Select:

```text
/Users/ttobone/MySecondBrain/Projects/forged-carbon-vectorizer/illustrator/forged_carbon_vectorizer.jsx
```

The launcher asks for:

- scan image
- output folder
- min area
- line spacing
- line width
- simplify amount

It then runs the Python converter and opens `output/05_combined_artwork.svg` as a new Illustrator document. Opening as a new document usually preserves SVG editability and grouping better than placing into an existing document.

Optional macOS script installation path:

```text
/Applications/Adobe Illustrator 2026/Presets.localized/en_US/Scripts/
```

Your Illustrator version or language folder may differ. Restart Illustrator after adding the script.

## Illustrator Python path note

Illustrator JSX may not inherit the same `PATH` as Terminal. If Illustrator cannot find `python3`, run this in Terminal:

```bash
which python3
```

Then edit `illustrator/forged_carbon_vectorizer.jsx` and replace:

```javascript
var pythonCommand = "python3";
```

with the absolute path, for example:

```javascript
var pythonCommand = "/opt/homebrew/bin/python3";
```

If you use the project virtual environment, use:

```javascript
var pythonCommand = "/Users/ttobone/MySecondBrain/Projects/forged-carbon-vectorizer/.venv/bin/python";
```

## Pad-print tuning guide

- Increase `--min-area` to remove tiny fragments and fiber hairs.
- Increase `--line-spacing` to reduce hatching density.
- Increase `--simplify` to reduce jagged contours and anchor points.
- Increase `--min-line-length` to remove tiny hatch segments.
- Use `--max-chips` and `--max-paths` to keep Illustrator responsive.
- Try `--segmentation-mode edges` when adaptive threshold creates too many islands.
- Try `--segmentation-mode watershed` when large regions need more separation.
- Try `--orientation-method pca` if hatching direction looks unstable.
- Try `--invert` if dark/light segmentation feels reversed.
- Lower `--hatch-curve` if hatching looks too organic; raise it slightly if it still looks too straight.

Suggested plate interpretation:

- dark chip silhouettes
- mid-gray chips
- light or silver highlight chips
- directional hatching as gloss, clear, or highlight layer

Exact minimum printable line width depends on cliché, ink, pad, substrate, and supplier capability. v1 defaults are starting points only and must be validated through print trials.

## Troubleshooting

Python not found in Illustrator:

- Run `which python3` in Terminal.
- Put that absolute path into `pythonCommand` in the JSX file.

Missing packages:

- Activate the venv and run `pip install -r requirements.txt`.
- If JSX uses a different Python path, install packages into that Python too.

SVG too heavy or Illustrator is slow:

- Increase `--min-area`.
- Increase `--line-spacing`.
- Increase `--simplify`.
- Lower `--max-chips` or `--max-paths`.

Too many small paths:

- Increase `--min-area` and `--min-line-length`.
- Use `--segmentation-mode edges`.

Hatching direction looks wrong:

- Try `--orientation-method pca`.
- Try `--orientation-method auto`.
- Increase `--min-area` so orientation is estimated from larger, clearer regions.

Hatching looks too straight:

- Increase `--hatch-curve` gradually, for example `0.3`.
- Keep `--line-spacing` realistic for printing; overly dense curved hatching can make Illustrator heavy.

Segmentation does not match visual chips:

- Try `--segmentation-mode adaptive`, `edges`, and `watershed`.
- Try `--invert`.
- Use `--scale 0.5` for fast parameter tests.
