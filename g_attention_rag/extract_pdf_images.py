"""Extract embedded raster images from PDFs and write a page-level manifest."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pymupdf


SCRIPT_DIR = Path(__file__).resolve().parent


def _safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "document"


def extract_pdf_images(
    pdf_dir: Path,
    image_dir: Path,
) -> list[dict[str, Any]]:
    """Save each unique embedded raster image and record its PDF placements."""
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise ValueError(f"No PDFs found in {pdf_dir}")

    image_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for pdf_path in pdfs:
        document_images: dict[int, dict[str, Any]] = {}
        warnings: list[str] = []
        try:
            with pymupdf.open(pdf_path) as document:
                for page_index, page in enumerate(document, start=1):
                    page_xrefs: set[int] = set()
                    for image_info in page.get_images(full=True):
                        xref = int(image_info[0])
                        if xref <= 0 or xref in page_xrefs:
                            continue
                        page_xrefs.add(xref)
                        try:
                            asset = document_images.get(xref)
                            if asset is None:
                                pixmap = pymupdf.Pixmap(document, xref)
                                soft_mask_xref = int(image_info[1])
                                if soft_mask_xref > 0:
                                    mask = pymupdf.Pixmap(document, soft_mask_xref)
                                    pixmap = pymupdf.Pixmap(pixmap, mask)
                                if pixmap.n - pixmap.alpha > 3:
                                    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)

                                relative_path = Path(_safe_stem(pdf_path.stem)) / f"image_{xref}.png"
                                output_path = image_dir / relative_path
                                output_path.parent.mkdir(parents=True, exist_ok=True)
                                pixmap.save(output_path)
                                asset = {
                                    "xref": xref,
                                    "path": str((image_dir / relative_path).as_posix()),
                                    "width": pixmap.width,
                                    "height": pixmap.height,
                                    "placements": [],
                                }
                                document_images[xref] = asset

                            for rect in page.get_image_rects(xref):
                                asset["placements"].append({
                                    "page": page_index,
                                    "bbox": [round(float(value), 2) for value in rect],
                                })
                        except Exception as exc:  # Keep processing other PDF assets.
                            warnings.append(
                                f"Page {page_index}, image xref {xref}: {exc}"
                            )
        except Exception as exc:
            warnings.append(f"PDF open or parse: {exc}")

        manifest.append({
            "file": pdf_path.name,
            "images": list(document_images.values()),
            "image_count": len(document_images),
            "warnings": warnings,
        })
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf-dir", type=Path, default=SCRIPT_DIR / "data/raw/all_pdfs",
        help="Directory containing source PDF files",
    )
    parser.add_argument(
        "--image-dir", type=Path, default=SCRIPT_DIR / "data/raw/all_pdfs_images",
        help="Directory where extracted raster images are saved",
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=SCRIPT_DIR / "data/processed_graph/pdf_images_manifest.json",
        help="JSON manifest output path",
    )
    args = parser.parse_args(argv)

    try:
        manifest = extract_pdf_images(args.pdf_dir, args.image_dir)
    except ValueError as exc:
        parser.error(str(exc))

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    total_images = sum(item["image_count"] for item in manifest)
    print(f"PDFs: {len(manifest)}; extracted images: {total_images}")
    print(f"Image directory: {args.image_dir}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
