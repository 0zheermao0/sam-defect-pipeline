"""
Extract SAM-segmented component crops for manual KB curation.

Runs SAM3 on a directory of images, crops each detected instance,
and saves them organized by category. You then manually sort the
crops into normal/ or defective/ subdirs and bulk-add to the KB.

Output layout:
  <output_dir>/
    insulator/
      DJI_20250612_0130_V__001.jpg
      DJI_20250612_0130_V__002.jpg
      ...
    power_line/
      ...
    utility_pole/
      ...
    support_pole/
      ...
    manifest.csv   ← patch_id, image, category, bbox, score

After sorting crops manually:
  # Add a confirmed-normal crop:
  python3 rag_manager.py add <output_dir>/insulator/normal/xxx.jpg --cat insulator --label normal

  # Or bulk-add an entire sorted folder with the helper at the bottom of this file:
  python3 extract_crops.py --bulk-add <output_dir>/insulator/normal --cat insulator --label normal
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

# Reuse SAM3 helpers from main pipeline
from sam_gemma_pipeline import (
    CATEGORY_CONFIG,
    COMP_NMS_IOU,
    clamp_crop_box,
    dedupe_instances,
    extract_instances,
    is_valid_wire_instance,
)


def run_extract(args: argparse.Namespace) -> None:
    print("Loading SAM3 ...")
    from ultralytics.models.sam import SAM3SemanticPredictor

    predictor = SAM3SemanticPredictor(
        overrides={
            "conf": args.conf,
            "task": "segment",
            "mode": "predict",
            "model": str(args.model),
            "half": False,
            "save": False,
            "imgsz": args.imgsz,
            "project": str(Path(args.output_dir) / "_sam_tmp"),
            "name": "runs",
            "exist_ok": True,
        }
    )

    output_dir = Path(args.output_dir)
    categories = args.categories

    # Create per-category output dirs
    for cat in categories:
        (output_dir / cat).mkdir(parents=True, exist_ok=True)

    # Collect images
    input_dir = Path(args.input_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".JPG", ".JPEG", ".PNG"}
    images = sorted([p for p in input_dir.iterdir() if p.suffix in exts])
    if args.limit > 0:
        images = images[: args.limit]
    print(f"Found {len(images)} image(s) in {input_dir}")

    manifest_path = output_dir / "manifest.csv"
    manifest_fields = [
        "crop_filename", "category", "source_image",
        "instance_idx", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "sam_score",
    ]

    total_crops = 0
    with manifest_path.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=manifest_fields)
        writer.writeheader()

        for img_idx, image_path in enumerate(images, start=1):
            print(f"\n[{img_idx}/{len(images)}] {image_path.name}")
            with Image.open(image_path) as img:
                image = img.convert("RGB")
            width, height = image.size

            for category in categories:
                cfg = CATEGORY_CONFIG.get(category)
                if cfg is None:
                    continue

                component_prompts: list[str] = cfg["component_prompts"]
                comp_nms_iou = COMP_NMS_IOU.get(category, 0.50)

                predictor.set_image(str(image_path))
                results = predictor(text=component_prompts)
                raw_instances = extract_instances(results, component_prompts)
                instances = dedupe_instances(raw_instances, comp_nms_iou)

                if category == "power_line":
                    instances = [i for i in instances if is_valid_wire_instance(i)]

                cat_padding = 120 if category == "support_pole" else args.crop_padding

                saved = 0
                for inst_idx, inst in enumerate(instances, start=1):
                    if inst.bbox_xyxy is None:
                        continue
                    crop_box = clamp_crop_box(inst.bbox_xyxy, width, height, cat_padding)
                    if crop_box is None:
                        continue

                    crop_img = image.crop(crop_box)

                    # Filename: <stem>__<category>_<idx>.jpg
                    stem = image_path.stem[:40]  # truncate long drone filenames
                    fname = f"{stem}__{category}_{inst_idx:03d}.jpg"
                    crop_path = output_dir / category / fname
                    crop_img.convert("RGB").save(crop_path, quality=92)

                    bbox = inst.bbox_xyxy
                    writer.writerow({
                        "crop_filename": fname,
                        "category": category,
                        "source_image": image_path.name,
                        "instance_idx": inst_idx,
                        "bbox_x1": round(bbox[0], 1),
                        "bbox_y1": round(bbox[1], 1),
                        "bbox_x2": round(bbox[2], 1),
                        "bbox_y2": round(bbox[3], 1),
                        "sam_score": round(inst.score, 4) if inst.score is not None else "",
                    })
                    saved += 1

                print(f"  [{category}] {saved} crop(s) saved")
                total_crops += saved

    print(f"\nDone. {total_crops} total crops saved to {output_dir}")
    print(f"  Manifest: {manifest_path}")
    print()
    print("Next steps:")
    print("  1. Open each category folder and sort crops into normal/ or defective/ subfolders")
    print("  2. Bulk-add a sorted folder to KB:")
    print(f"     python3 extract_crops.py --bulk-add {output_dir}/insulator/normal --cat insulator --label normal")
    print(f"     python3 extract_crops.py --bulk-add {output_dir}/power_line/defective --cat power_line --label defective --code 断股")


def run_bulk_add(args: argparse.Namespace) -> None:
    """Bulk-add all .jpg/.jpeg/.png files in a folder to the KB."""
    from defect_rag import DefectKnowledgeBase

    folder = Path(args.bulk_add)
    if not folder.is_dir():
        print(f"ERROR: {folder} is not a directory", file=sys.stderr)
        sys.exit(1)

    kb = DefectKnowledgeBase(args.kb)
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    files = sorted([f for f in folder.iterdir() if f.suffix in exts])

    if not files:
        print(f"No image files found in {folder}")
        return

    print(f"Bulk-adding {len(files)} image(s) from {folder}")
    print(f"  → KB: {args.kb}  category: {args.cat}  label: {args.label}"
          + (f"  code: {args.code}" if args.code else "")
          + (f"  conf: {args.conf_level}" if args.conf_level else ""))

    added = 0
    for f in files:
        try:
            img = Image.open(f).convert("RGB")
            pid = kb.add_patch(
                img=img,
                category=args.cat,
                label=args.label,
                defect_code=args.code or "",
                confidence=args.conf_level or "",
                source_image=str(f),
                notes=args.notes or "",
                reviewed=True,
            )
            print(f"  + {f.name} → {pid}")
            added += 1
        except Exception as e:
            print(f"  ! {f.name} failed: {e}", file=sys.stderr)

    print(f"\nAdded {added}/{len(files)} patches to KB.")
    stats = kb.stats()
    print("KB stats:")
    for cat, counts in stats.items():
        n, d, p = counts.get("normal", 0), counts.get("defective", 0), counts.get("pending", 0)
        if n + d + p > 0:
            print(f"  {cat:<16} normal={n}  defective={d}  pending={p}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract SAM crops for KB curation, or bulk-add sorted crops to KB"
    )

    # --- Extract mode ---
    p.add_argument("--model", default="SAM3/sam3.1_multiplex.pt")
    p.add_argument("--input-dir", help="Directory of input images (extract mode)")
    p.add_argument("--output-dir", default="crops_for_review",
                   help="Where to save extracted crops")
    p.add_argument("--categories", nargs="+",
                   default=["insulator", "power_line", "utility_pole", "support_pole"],
                   choices=list(CATEGORY_CONFIG.keys()))
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=644)
    p.add_argument("--crop-padding", type=int, default=48)
    p.add_argument("--limit", type=int, default=0, help="Limit images (0=all)")

    # --- Bulk-add mode ---
    p.add_argument("--bulk-add", metavar="FOLDER",
                   help="Bulk-add all images in FOLDER to KB (skips SAM extraction)")
    p.add_argument("--cat", choices=["insulator", "power_line", "utility_pole", "support_pole"],
                   help="Category for bulk-add")
    p.add_argument("--label", choices=["normal", "defective", "pending"],
                   help="Label for bulk-add")
    p.add_argument("--code", help="Defect code for bulk-add (e.g. 裂缝)")
    p.add_argument("--conf-level", choices=["HIGH", "MED"],
                   help="Confidence for bulk-add")
    p.add_argument("--notes", help="Notes for bulk-add")
    p.add_argument("--kb", default="defect_kb", help="KB root directory")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.bulk_add:
        if not args.cat or not args.label:
            print("ERROR: --bulk-add requires --cat and --label", file=sys.stderr)
            sys.exit(1)
        run_bulk_add(args)
    elif args.input_dir:
        run_extract(args)
    else:
        print("ERROR: provide --input-dir (extract) or --bulk-add FOLDER (add to KB)", file=sys.stderr)
        sys.exit(1)
