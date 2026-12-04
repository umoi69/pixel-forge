<div align="center">

# pixel_forge

**AI image in → true pixels out.**

Forge AI "pixel-art-style" images into **true, grid-aligned pixel sprites** — with the features other converters skip: cross-frame grid locking, palette locking, and engine-ready sprite sheets.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Pure Python](https://img.shields.io/badge/deps-Pillow%20%2B%20NumPy-orange)](pyproject.toml)
[![No API keys](https://img.shields.io/badge/API%20keys-none-success)](#install)

Pure Python. No GPU, no signup, no quotas.

<img src="docs/banner.png" alt="pixel_forge banner: soft AI image in, true pixel sprite out" width="720"/>

<img src="docs/demo.gif" alt="demo: a soft AI opossum snapping into a true 64x64 pixel sprite" width="480"/>

</div>

## Why another converter?

Converters like [Real-PixelArt](https://github.com/Bocchi-The-Glock/Real-PixelArt) or the [Pixel Art Fixer](https://retrodiffusion.ai/tools/pixel-art-fixer/) snap one image to a grid. That's table stakes — pixel_forge starts there and adds what animation and game-asset pipelines actually need:

| Feature | pixel_forge | Typical converters |
|---|---|---|
| Grid detection + snap | ✅ | ✅ |
| Palette lock from reference image | ✅ (`--palette`) | rare |
| **One grid + one palette across all frames** | ✅ (`--frames … --lock-grid`) | — |
| Engine-ready sheet + `atlas.json` frame rects | ✅ (`--sheet`) | — |
| Palette export to GIMP/Aseprite `.gpl` | ✅ (`--export-palette`) | — |
| Batch a whole folder + `manifest.json` | ✅ (`--batch`) | — |
| Grid report (`report.json`) per image | ✅ | — |

**Cross-frame locking** is the headline: detect the grid once and the palette once, then force every frame of a walk cycle onto them. Cell size and colors stay identical from frame to frame instead of breathing — the failure mode of per-frame converters.

## Install

```sh
pip install .          # from a clone of this repo
```

Requires Python 3.10+, Pillow, NumPy.

## Usage

**Single image** — snap to a forced 64×64 grid, lock colors to a reference palette:

```sh
pixel_forge input.png out/ --size 64x64 --palette ref.png --preview 8
```

Outputs: `native.png` (true pixels), `preview-x8.png` (nearest-neighbor upscale), `grid.png` (detected grid overlay), `report.json`.

**Animation frames** — one grid, one palette, every frame:

```sh
pixel_forge frame0.png out/ --size 64x64 \
  --frames frame1.png frame2.png frame3.png \
  --lock-grid --sheet --export-palette out/palette.gpl
```

Outputs one `frame_NN.png` per input, `sheet.png` (horizontal atlas), `atlas.json` (frame rectangles your engine can sample directly), and `palette.gpl`.

**Batch a folder:**

```sh
pixel_forge raw/ out/ --batch --size 64x64
```

## Notes

- Auto grid detection works best when the source has a real implied grid (downscaled or grid-drawn pixel art). Soft AI generations usually have none — pass `--size WxH` to force the target resolution.
- The vendored engine (`pixel_forge/core.py`) is derived from [True Pixel](https://github.com/YiTongHu-SC/true-pixel) (MIT). See `LICENSE-TruePixel`.
- This tool converts images; it does not generate them. Pair it with any image generator.

## License

MIT — see [LICENSE](LICENSE).
