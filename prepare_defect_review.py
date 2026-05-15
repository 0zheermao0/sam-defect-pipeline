from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MANIFEST_FIELDS = [
    "asset_id",
    "image_name",
    "category",
    "bbox_xyxy",
    "mask_path",
    "crop_path",
    "masked_crop_path",
    "suggested_review_priority",
    "defect_status",
    "defect_type",
    "severity",
    "notes",
]
SUMMARY_FIELDS = [
    "output_dir",
    "category",
    "image_count",
    "instance_count",
    "nonzero_image_count",
    "review_flag_count",
    "exported_mask_count",
    "exported_crop_count",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare human defect-review artifacts from SAM instance exports.")
    parser.add_argument("segmentation_dirs", nargs="+", help="Segmentation output directories containing instances.jsonl")
    parser.add_argument("--image-root", default="", help="Original image root if image_path in instances.jsonl is missing")
    parser.add_argument("--output-dir", default="defect_review_package", help="Directory for review package outputs")
    parser.add_argument("--instances-jsonl", default="instances.jsonl", help="Per-directory instances JSONL filename")
    parser.add_argument("--review-csv", default="mask_quality_review.csv", help="Per-directory mask quality review CSV filename")
    parser.add_argument("--contact-sheet-cols", type=int, default=5, help="Number of columns in category contact sheets")
    parser.add_argument("--thumb-size", type=int, default=220, help="Contact sheet thumbnail size in pixels")
    parser.add_argument("--summary-csv", default="summary.csv", help="Aggregate summary CSV filename in output dir")
    return parser.parse_args()


def require_dir(path: str, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    if not resolved.is_dir():
        raise NotADirectoryError(f"{label} is not a directory: {resolved}")
    return resolved


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def load_review_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_path(value: Any, base_dir: Path | None = None) -> Path | None:
    if not value:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def find_image_path(row: dict[str, Any], image_root: Path | None) -> Path | None:
    image_path = as_path(row.get("image_path"))
    if image_path is not None and image_path.exists():
        return image_path
    image_name = row.get("image_name")
    if image_root is not None and image_name:
        candidate = image_root / str(image_name)
        if candidate.exists():
            return candidate.resolve()
    return None


def parse_bbox(value: Any) -> list[float] | None:
    if isinstance(value, list) and len(value) == 4:
        try:
            return [float(item) for item in value]
        except (TypeError, ValueError):
            return None
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parse_bbox(parsed)
    return None


def crop_box_from_bbox(bbox: list[float] | None, width: int, height: int, padding: int = 0) -> tuple[int, int, int, int] | None:
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    left = max(0, int(math.floor(x1)) - padding)
    top = max(0, int(math.floor(y1)) - padding)
    right = min(width, int(math.ceil(x2)) + padding)
    bottom = min(height, int(math.ceil(y2)) + padding)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def safe_name(value: str) -> str:
    clean = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)
    return clean.strip("_") or "asset"


def priority_for_instance(row: dict[str, Any]) -> str:
    flags = row.get("review_flags") or []
    if isinstance(flags, str):
        flags = [flag for flag in flags.split(";") if flag]
    score = row.get("score")
    low_score = False
    if score is not None and score != "":
        try:
            low_score = float(score) < 0.40
        except (TypeError, ValueError):
            low_score = False
    if flags or low_score:
        return "high"
    return "normal"


def priority_for_zero_detection(row: dict[str, str]) -> str:
    flags = row.get("review_flags", "")
    return "highest" if "zero_detections" in flags else "high"


def copy_crop(row: dict[str, Any], image_path: Path | None, category: str, asset_id: str, output_dir: Path) -> Path | None:
    destination = output_dir / "crops" / category / f"{asset_id}.jpg"
    source = as_path(row.get("crop_path"))
    if source is not None and source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return destination
    if image_path is None:
        return None
    bbox = parse_bbox(row.get("bbox_xyxy"))
    with Image.open(image_path) as image_handle:
        image = image_handle.convert("RGB")
        crop_box = crop_box_from_bbox(bbox, image.width, image.height)
        if crop_box is None:
            return None
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.crop(crop_box).save(destination, quality=95)
    return destination


def create_masked_crop(row: dict[str, Any], image_path: Path | None, category: str, asset_id: str, output_dir: Path) -> Path | None:
    mask_path = as_path(row.get("mask_path"))
    if mask_path is None or not mask_path.exists():
        return None
    bbox = parse_bbox(row.get("bbox_xyxy"))
    destination = output_dir / "masked_crops" / category / f"{asset_id}.png"
    with Image.open(mask_path) as mask_handle:
        mask = mask_handle.convert("L")
        if image_path is not None and image_path.exists():
            with Image.open(image_path) as image_handle:
                image = image_handle.convert("RGBA")
                if image.size != mask.size:
                    mask = mask.resize(image.size, Image.Resampling.NEAREST)
                alpha = np.asarray(mask) > 0
                image_array = np.asarray(image).copy()
                image_array[..., 3] = (alpha.astype(np.uint8) * 255)
                masked = Image.fromarray(image_array)
        else:
            masked = Image.new("RGBA", mask.size, (255, 255, 255, 0))
            masked.putalpha(mask)
        crop_box = crop_box_from_bbox(bbox, masked.width, masked.height)
        if crop_box is not None:
            masked = masked.crop(crop_box)
        destination.parent.mkdir(parents=True, exist_ok=True)
        masked.save(destination)
    return destination


def write_contact_sheets(output_dir: Path, manifest_rows: list[dict[str, str]], columns: int, thumb_size: int) -> None:
    by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manifest_rows:
        crop_path = as_path(row.get("masked_crop_path")) or as_path(row.get("crop_path"))
        if crop_path is not None and crop_path.exists():
            by_category[row["category"]].append(row)

    sheets_dir = output_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    for category, rows in sorted(by_category.items()):
        for sheet_index, start in enumerate(range(0, len(rows), columns * columns), start=1):
            sheet_rows = rows[start:start + columns * columns]
            cell_w = thumb_size
            cell_h = thumb_size + 34
            rows_count = math.ceil(len(sheet_rows) / columns)
            sheet = Image.new("RGB", (columns * cell_w, rows_count * cell_h), "white")
            draw = ImageDraw.Draw(sheet)
            for idx, row in enumerate(sheet_rows):
                crop_path = as_path(row.get("masked_crop_path")) or as_path(row.get("crop_path"))
                if crop_path is None or not crop_path.exists():
                    continue
                with Image.open(crop_path) as crop_handle:
                    thumb = crop_handle.convert("RGB")
                    thumb.thumbnail((thumb_size, thumb_size))
                    x = (idx % columns) * cell_w + (cell_w - thumb.width) // 2
                    y = (idx // columns) * cell_h
                    sheet.paste(thumb, (x, y))
                label = f"{row['asset_id']} {row['suggested_review_priority']}"
                draw.text(((idx % columns) * cell_w + 4, (idx // columns) * cell_h + thumb_size + 4), label[:36], fill="black", font=font)
            sheet_path = sheets_dir / f"{category}_sheet_{sheet_index:04d}.jpg"
            sheet.save(sheet_path, quality=92)


def summarize(segmentation_dir: Path, rows: list[dict[str, Any]], review_rows: list[dict[str, str]]) -> dict[str, Any]:
    category = ""
    if rows:
        category = str(rows[0].get("category", ""))
    elif review_rows:
        category = str(review_rows[0].get("category", ""))
    image_names = {str(row.get("image_name", "")) for row in rows if row.get("image_name")}
    image_names.update(str(row.get("image_name", "")) for row in review_rows if row.get("image_name"))
    nonzero_images = {str(row.get("image_name", "")) for row in rows if row.get("image_name")}
    review_flag_count = sum(1 for row in rows if row.get("review_flags")) + len(review_rows)
    mask_paths = [as_path(row.get("mask_path")) for row in rows]
    crop_paths = [as_path(row.get("crop_path")) for row in rows]
    exported_mask_count = sum(1 for path in mask_paths if path is not None and path.exists())
    exported_crop_count = sum(1 for path in crop_paths if path is not None and path.exists())
    return {
        "output_dir": str(segmentation_dir),
        "category": category,
        "image_count": len(image_names),
        "instance_count": len(rows),
        "nonzero_image_count": len(nonzero_images),
        "review_flag_count": review_flag_count,
        "exported_mask_count": exported_mask_count,
        "exported_crop_count": exported_crop_count,
    }


def main() -> None:
    args = parse_args()
    segmentation_dirs = [require_dir(path, "segmentation output directory") for path in args.segmentation_dirs]
    image_root = require_dir(args.image_root, "image root") if args.image_root else None
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    summary_rows: list[dict[str, Any]] = []

    for segmentation_dir in segmentation_dirs:
        instance_rows = load_jsonl(segmentation_dir / args.instances_jsonl)
        review_rows = load_review_rows(segmentation_dir / args.review_csv)
        summary_rows.append(summarize(segmentation_dir, instance_rows, review_rows))

        for row in instance_rows:
            category = safe_name(str(row.get("category") or "object"))
            image_name = str(row.get("image_name") or "unknown_image")
            image_stem = Path(image_name).stem
            instance_index = str(row.get("instance_index") or "0")
            asset_id = safe_name(f"{category}_{image_stem}_{int(instance_index):04d}" if instance_index.isdigit() else f"{category}_{image_stem}_{instance_index}")
            image_path = find_image_path(row, image_root)
            crop_path = copy_crop(row, image_path, category, asset_id, output_dir)
            masked_crop_path = create_masked_crop(row, image_path, category, asset_id, output_dir)
            manifest_rows.append({
                "asset_id": asset_id,
                "image_name": image_name,
                "category": category,
                "bbox_xyxy": json.dumps(row.get("bbox_xyxy"), ensure_ascii=False),
                "mask_path": str(as_path(row.get("mask_path")) or ""),
                "crop_path": str(crop_path or ""),
                "masked_crop_path": str(masked_crop_path or ""),
                "suggested_review_priority": priority_for_instance(row),
                "defect_status": "unlabeled",
                "defect_type": "",
                "severity": "",
                "notes": "",
            })

        for row in review_rows:
            if "zero_detections" not in row.get("review_flags", ""):
                continue
            category = safe_name(row.get("category") or "object")
            image_name = row.get("image_name") or "unknown_image"
            image_stem = Path(image_name).stem
            asset_id = safe_name(f"{category}_{image_stem}_zero_detection")
            manifest_rows.append({
                "asset_id": asset_id,
                "image_name": image_name,
                "category": category,
                "bbox_xyxy": "",
                "mask_path": "",
                "crop_path": "",
                "masked_crop_path": "",
                "suggested_review_priority": priority_for_zero_detection(row),
                "defect_status": "unlabeled",
                "defect_type": "",
                "severity": "",
                "notes": "zero detections; review source image for missed asset",
            })

    manifest_path = output_dir / "review_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary_path = output_dir / args.summary_csv
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    write_contact_sheets(output_dir, manifest_rows, args.contact_sheet_cols, args.thumb_size)

    print(f"review manifest saved to {manifest_path}")
    print(f"aggregate summary saved to {summary_path}")
    print(f"contact sheets saved to {output_dir / 'contact_sheets'}")
    print(f"manifest_rows={len(manifest_rows)}")


if __name__ == "__main__":
    main()
