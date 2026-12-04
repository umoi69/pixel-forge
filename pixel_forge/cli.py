#!/usr/bin/env python3
"""pixel_forge — forge AI "pixel-art-style" images into true, grid-aligned pixel sprites.

Three modes:
  single   pixel_forge IN.png OUTDIR [--size WxH] [--palette ref.png] ...
  frames   pixel_forge IN.png OUTDIR --frames f1.png f2.png ... --lock-grid [--sheet]
  batch    pixel_forge INDIR OUTDIR --batch

Differentiators over other converters:
  * --lock-grid: one grid + one palette enforced across every frame, so a walk
    cycle keeps identical cell size and colors instead of breathing per frame.
  * --sheet + atlas.json: engine-ready horizontal sheet plus machine-readable
    frame rectangles, no editor required.
  * --export-palette: write the locked palette as a GIMP/Aseprite .gpl file.
  * --batch: forge a whole folder, one report per image plus a manifest.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    from . import core
except ImportError:  # run as a plain script from the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import core


def load_rgba(path):
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"{path}: animated images are not supported")
        return ImageOps.exif_transpose(image).convert("RGBA")


def detect_grid(im):
    """Detect the implied grid; return (xs, ys, issues)."""
    axes, issues = core.detect(im)
    bounds = [core.boundaries(n, options[0]) if options else np.array([0, n])
              for n, options in zip(im.size, axes)]
    if not all(axes):
        raise ValueError("no periodic grid detected; try --size WxH to force one")
    return bounds[0], bounds[1], issues


def palette_from_array(result, max_colors=256):
    """Most frequent opaque colors of a forged frame, as an (n,3) int array."""
    rgb = result[:, :, :3][result[:, :, 3] > 0]
    if rgb.size == 0:
        raise ValueError("frame has no visible pixels")
    colors, counts = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(-counts)[:max_colors]
    return colors[order].astype(np.int32)


def save_preview(native, outdir, max_side=2048):
    scale = min(8, max(1, max_side // max(native.size)))
    path = Path(outdir) / f"preview-x{scale}.png"
    native.resize((native.width * scale, native.height * scale),
                  Image.Resampling.NEAREST).save(path)
    return scale


def export_gpl(colors, path, name="pixel_forge"):
    """Write colors as a GIMP palette (.gpl), importable by Aseprite."""
    lines = ["GIMP Palette", f"Name: {name}", "#", "  R  G  B"]
    for r, g, b in colors:
        lines.append(f"{r:3d} {g:3d} {b:3d}   #{r:02X}{g:02X}{b:02X}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def assemble_sheet(frames, out_path):
    """Pure-Python horizontal sprite sheet; returns (sheet_size, frame_rects)."""
    heights = [f.height for f in frames]
    width = sum(f.width for f in frames)
    height = max(heights)
    sheet = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    rects, x = [], 0
    for f in frames:
        sheet.paste(f, (x, 0))
        rects.append(dict(x=x, y=0, w=f.width, h=f.height))
        x += f.width
    sheet.save(out_path)
    return [width, height], rects


# ---------------------------------------------------------------- single mode

def run_single(a):
    """Delegate to the vendored engine (grid.png / native.png / report.json)."""
    ns = argparse.Namespace(
        input=Path(a.input), output=Path(a.outdir), size=a.size,
        sampling=a.sampling, alpha="binary" if a.alpha == "binary" else "preserve",
        fit=a.fit, sprite_height=None, bottom_margin=None, detail_point=[],
        palette=Path(a.palette) if a.palette else None)
    report = core.run(ns)
    native = Path(a.outdir) / ("native.png" if report["status"] == "ok" else "candidate.png")
    print(f"[forge] {report['status']} native={report.get('native_size')} "
          f"issues={report.get('issues', []) or 'none'}")
    if native.exists() and a.preview:
        save_preview(Image.open(native), a.outdir)
    if a.export_palette and native.exists():
        arr = np.asarray(Image.open(native).convert("RGBA"))
        export_gpl(palette_from_array(arr), a.export_palette)
        print(f"[palette] {a.export_palette}")
    return report


# ---------------------------------------------------------------- frames mode

def run_frames(a):
    outdir = Path(a.outdir)
    if outdir.exists() and any(outdir.iterdir()):
        raise ValueError(f"{outdir}: output directory is not empty")
    outdir.mkdir(parents=True, exist_ok=True)

    base = load_rgba(a.input)
    if a.size:
        xs = np.rint(np.linspace(0, base.width, a.size[0] + 1)).astype(int)
        ys = np.rint(np.linspace(0, base.height, a.size[1] + 1)).astype(int)
        issues = []
        forced = list(a.size)
    else:
        xs, ys, issues = detect_grid(base)
        forced = [len(xs) - 1, len(ys) - 1]
    grid = dict(pitch_x=float(np.median(np.diff(xs))), pitch_y=float(np.median(np.diff(ys))),
                native=forced)

    palette = core.read_palette(a.palette) if a.palette else None
    paths = [a.input] + list(a.frames)
    frames, records = [], []
    for i, path in enumerate(paths):
        im = base if i == 0 else load_rgba(path)
        if im.size != base.size:
            raise ValueError(f"{path}: size {im.size} differs from first frame {base.size}")
        result = core.reconstruct(im, xs, ys, "binary" if a.alpha == "binary" else "preserve",
                                  palette)
        if palette is None:  # lock palette from the first frame
            palette = palette_from_array(np.asarray(result))
        name = f"frame_{i:02d}.png"
        result.save(outdir / name)
        frames.append(result)
        records.append(dict(file=name, source=str(path)))
        print(f"[frame] {name} <- {path}")

    if a.export_palette:
        export_gpl(palette, a.export_palette)
        print(f"[palette] {a.export_palette}")

    atlas = dict(frames=records, grid=grid,
                 palette_size=int(len(palette)) if palette is not None else 0,
                 grid_locked=True, issues=issues)
    if a.sheet:
        size, rects = assemble_sheet(frames, outdir / "sheet.png")
        atlas["sheet"] = dict(file="sheet.png", size=size, frame_rects=rects)
        print(f"[sheet] sheet.png ({size[0]}x{size[1]})")
    (outdir / "atlas.json").write_text(json.dumps(atlas, indent=2), encoding="utf-8")
    if a.preview:
        save_preview(frames[0], outdir)
    print(f"[done] {len(frames)} frames, grid {forced[0]}x{forced[1]} locked")
    return atlas


# ---------------------------------------------------------------- batch mode

def run_batch(a):
    indir, outdir = Path(a.input), Path(a.outdir)
    pngs = sorted(p for p in indir.iterdir() if p.suffix.lower() == ".png")
    if not pngs:
        raise ValueError(f"{indir}: no PNG files found")
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for path in pngs:
        dest = outdir / path.stem
        ns = argparse.Namespace(
            input=path, output=dest, size=a.size, sampling=a.sampling,
            alpha="binary" if a.alpha == "binary" else "preserve", fit=a.fit,
            sprite_height=None, bottom_margin=None, detail_point=[],
            palette=Path(a.palette) if a.palette else None)
        try:
            report = core.run(ns)
            native = dest / ("native.png" if report["status"] == "ok" else "candidate.png")
            if a.preview and native.exists():
                save_preview(Image.open(native), dest)
            manifest.append(dict(source=path.name, outdir=dest.name,
                                 status=report["status"],
                                 native_size=report.get("native_size"),
                                 issues=report.get("issues", [])))
            print(f"[batch] {path.name} -> {dest.name} ({report['status']})")
        except (ValueError, OSError) as exc:
            manifest.append(dict(source=path.name, outdir=dest.name,
                                 status="failed", error=str(exc)))
            print(f"[batch] {path.name} FAILED: {exc}")
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] {len(manifest)} images, see {outdir / 'manifest.json'}")
    return manifest


# ---------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(prog="pixel_forge", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("outdir")
    p.add_argument("--size", type=core.native_size, help="force WxH output grid")
    p.add_argument("--palette", help="reference palette PNG; lock output colors to it")
    p.add_argument("--sampling", choices=["weighted", "nearest"], default="weighted")
    p.add_argument("--alpha", choices=["binary", "smooth"], default="binary")
    p.add_argument("--preview", type=int, default=8, help="preview upscale factor, 0=skip")
    p.add_argument("--fit", choices=["crop", "pad"], help="aspect handling with --size")
    p.add_argument("--export-palette", metavar="FILE.gpl",
                   help="write the locked palette as a GIMP/Aseprite .gpl file")
    p.add_argument("--frames", nargs="+", metavar="F.png",
                   help="extra frames of the same character (frames mode)")
    p.add_argument("--lock-grid", action="store_true",
                   help="frames mode: detect one grid and one palette, apply to all frames")
    p.add_argument("--sheet", action="store_true", help="frames mode: also build sheet.png")
    p.add_argument("--batch", action="store_true", help="batch mode: input is a directory")
    a = p.parse_args(argv)

    try:
        if a.batch:
            run_batch(a)
        elif a.frames:
            if not a.lock_grid:
                print("hint: --frames without --lock-grid detects a grid per frame; "
                      "add --lock-grid to force one grid + one palette", file=sys.stderr)
            run_frames(a)
        else:
            run_single(a)
    except (ValueError, OSError) as exc:
        p.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
