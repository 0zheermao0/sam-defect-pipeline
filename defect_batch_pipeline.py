from __future__ import annotations

import argparse
import csv
import gc
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from defect_detection_config import DEFECT_PROMPT_SETS, score_defect_candidate
    HAS_DEFECT_CONFIG = True
except ImportError:
    HAS_DEFECT_CONFIG = False
    score_defect_candidate = None  # type: ignore[assignment]
    DEFECT_PROMPT_SETS = {
        "insulator": {
            "component_prompts": ["insulator", "electrical insulator"],
            "defect_prompts": ["cracked insulator", "damaged insulator", "chipped insulator"],
        },
        "power_line": {
            "component_prompts": ["power line", "power cable"],
            "defect_prompts": ["broken wire strand", "frayed cable", "scattered wire strands"],
        },
        "utility_pole": {
            "component_prompts": ["utility pole", "electric pole"],
            "defect_prompts": ["cracked utility pole", "broken utility pole", "damaged pole"],
        },
        "support_pole": {
            "component_prompts": ["support pole", "support rod"],
            "defect_prompts": ["displaced support rod", "loose support fitting"],
        },
    }

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFECT_SUMMARY_FIELDS = [
    "image_name",
    "category",
    "component_count",
    "defect_count",
    "defect_types_found",
]


@dataclass
class Instance:
    mask: np.ndarray
    bbox_xyxy: list[float] | None
    score: float | None
    source_prompt: str | None


@dataclass
class DefectInstance:
    mask: np.ndarray
    bbox_xyxy: list[float] | None
    score: float | None
    source_prompt: str | None
    component_index: int
    defect_type_guess: str
    flags: list[str] = field(default_factory=list)
    crop_path: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch training-free defect detection with SAM3 two-stage pipeline.")
    parser.add_argument("--model", required=True, help="Path to SAM3.1 checkpoint")
    parser.add_argument("--input-dir", required=True, help="Directory containing input images")
    parser.add_argument("--output-dir", default="defect_results", help="Directory to write outputs")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(DEFECT_PROMPT_SETS.keys()),
        help="Component categories to detect defects for",
    )
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold for component stage")
    parser.add_argument("--defect-conf", type=float, default=0.20, help="Confidence threshold for defect stage")
    parser.add_argument("--imgsz", type=int, default=644, help="Inference image size")
    parser.add_argument("--save-vis", action="store_true", help="Save defect visualizations")
    parser.add_argument("--export-crops", action="store_true", help="Save crop per component instance")
    parser.add_argument("--limit", type=int, default=0, help="Max images to process; 0 means all")
    parser.add_argument("--crop-padding", type=int, default=48, help="Pixel padding around component crops for defect stage")
    parser.add_argument("--iou-threshold", type=float, default=0.65, help="IoU threshold for defect deduplication")
    return parser.parse_args()


def require_path(path: str, label: str, *, directory: bool = False) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    if directory and not resolved.is_dir():
        raise NotADirectoryError(f"{label} is not a directory: {resolved}")
    return resolved


def list_images(input_dir: Path) -> list[Path]:
    return sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def tensor_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def extract_instances(results: Any, prompts: list[str]) -> list[Instance]:
    if not results:
        return []
    result = results[0]
    if result.masks is None:
        return []
    masks = tensor_to_numpy(result.masks.data).astype(bool)
    if masks.ndim == 2:
        masks = masks[None, :, :]
    boxes_array: np.ndarray | None = None
    if result.boxes is not None and getattr(result.boxes, "data", None) is not None:
        boxes_array = tensor_to_numpy(result.boxes.data)
    instances: list[Instance] = []
    for index, mask in enumerate(masks):
        bbox: list[float] | None = None
        score: float | None = None
        source_prompt: str | None = None
        if boxes_array is not None and index < len(boxes_array):
            row = boxes_array[index]
            if len(row) >= 4:
                bbox = [float(v) for v in row[:4]]
            if len(row) >= 5:
                score = float(row[4])
            if len(row) >= 6:
                cls_index = int(row[5])
                if 0 <= cls_index < len(prompts):
                    source_prompt = prompts[cls_index]
        if bbox is None:
            bbox = bbox_from_mask(mask)
        instances.append(Instance(mask=mask, bbox_xyxy=bbox, score=score, source_prompt=source_prompt))
    return instances


def bbox_from_mask(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection = np.logical_and(left, right).sum()
    union = np.logical_or(left, right).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def dedupe_instances(instances: list[Instance], iou_threshold: float) -> list[Instance]:
    ordered = sorted(
        instances,
        key=lambda item: (item.score is not None, item.score or 0.0, int(item.mask.sum())),
        reverse=True,
    )
    kept: list[Instance] = []
    for instance in ordered:
        if all(mask_iou(instance.mask, k.mask) < iou_threshold for k in kept):
            kept.append(instance)
    return kept


def morph_mask(mask: np.ndarray, open_radius: int, close_radius: int, iterations: int) -> np.ndarray:
    if iterations <= 0 or (open_radius <= 0 and close_radius <= 0):
        return mask.astype(bool)
    from PIL import ImageFilter
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    for _ in range(iterations):
        if open_radius > 0:
            image = image.filter(ImageFilter.MinFilter(open_radius * 2 + 1))
            image = image.filter(ImageFilter.MaxFilter(open_radius * 2 + 1))
        if close_radius > 0:
            image = image.filter(ImageFilter.MaxFilter(close_radius * 2 + 1))
            image = image.filter(ImageFilter.MinFilter(close_radius * 2 + 1))
    return np.asarray(image) > 127


def clamp_crop_box(bbox: list[float] | None, width: int, height: int, padding: int) -> tuple[int, int, int, int] | None:
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    left = max(0, int(np.floor(x1)) - padding)
    top = max(0, int(np.floor(y1)) - padding)
    right = min(width, int(np.ceil(x2)) + padding)
    bottom = min(height, int(np.ceil(y2)) + padding)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def infer_defect_type(source_prompt: str | None) -> str:
    if not source_prompt:
        return "unknown_defect"
    return source_prompt.replace(" ", "_")


def transform_instance_to_full(
    instance: Instance,
    crop_left: int,
    crop_top: int,
    full_width: int,
    full_height: int,
) -> Instance:
    local_mask = instance.mask
    full_mask = np.zeros((full_height, full_width), dtype=bool)
    crop_h, crop_w = local_mask.shape
    dest_top = crop_top
    dest_left = crop_left
    dest_bottom = min(crop_top + crop_h, full_height)
    dest_right = min(crop_left + crop_w, full_width)
    src_bottom = dest_bottom - crop_top
    src_right = dest_right - crop_left
    if dest_bottom > dest_top and dest_right > dest_left:
        full_mask[dest_top:dest_bottom, dest_left:dest_right] = local_mask[:src_bottom, :src_right]

    full_bbox: list[float] | None = None
    if instance.bbox_xyxy is not None:
        lx1, ly1, lx2, ly2 = instance.bbox_xyxy
        full_bbox = [
            crop_left + lx1,
            crop_top + ly1,
            crop_left + lx2,
            crop_top + ly2,
        ]

    return Instance(
        mask=full_mask,
        bbox_xyxy=full_bbox,
        score=instance.score,
        source_prompt=instance.source_prompt,
    )


def save_defect_visualization(
    image: Image.Image,
    component_instances: list[Instance],
    defect_instances: list[DefectInstance],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    transparent = Image.new("RGBA", base.size, (0, 0, 0, 0))

    for instance in component_instances:
        color = (0, 200, 0, 100)
        alpha = Image.fromarray(instance.mask.astype(np.uint8) * color[3])
        color_layer = Image.new("RGBA", base.size, color)
        overlay.alpha_composite(Image.composite(color_layer, transparent, alpha))

    for defect in defect_instances:
        color = (220, 30, 30, 160)
        alpha = Image.fromarray(defect.mask.astype(np.uint8) * color[3])
        color_layer = Image.new("RGBA", base.size, color)
        overlay.alpha_composite(Image.composite(color_layer, transparent, alpha))

    composite = Image.alpha_composite(base, overlay).convert("RGBA")
    draw = ImageDraw.Draw(composite)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()

    for defect in defect_instances:
        if defect.bbox_xyxy is not None:
            x1, y1, x2, y2 = defect.bbox_xyxy
            label = f"{defect.defect_type_guess} {defect.score:.2f}" if defect.score is not None else defect.defect_type_guess
            draw.rectangle([x1, y1, x2, y2], outline=(220, 30, 30, 255), width=2)
            draw.text((x1 + 2, max(0, y1 - 16)), label, fill=(255, 255, 255, 255), font=font)

    composite.convert("RGB").save(path, quality=92)


def process_image(
    image_path: Path,
    image: Image.Image,
    predictor: Any,
    categories: list[str],
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    width, height = image.size
    image_area = width * height
    defect_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    crops_dir = output_dir / "component_crops"
    vis_dir = output_dir / "defect_visualizations"

    all_component_instances: list[Instance] = []
    all_defect_instances: list[DefectInstance] = []

    for category in categories:
        prompt_set = DEFECT_PROMPT_SETS.get(category)
        if prompt_set is None:
            print(f"  [warn] no prompt set for category '{category}', skipping")
            summary_rows.append({
                "image_name": image_path.name,
                "category": category,
                "component_count": 0,
                "defect_count": 0,
                "defect_types_found": "",
            })
            continue

        component_prompts: list[str] = prompt_set["component_prompts"]
        defect_prompts: list[str] = prompt_set["defect_prompts"]

        # Stage 1: detect component instances
        predictor.set_image(str(image_path))
        comp_results = predictor(text=component_prompts)
        component_instances = extract_instances(comp_results, component_prompts)
        del comp_results
        # Dedup overlapping component detections before stage 2 to avoid redundant crops
        # Tighter thresholds for categories prone to over-detection
        if category == "insulator":
            comp_nms_iou = 0.30  # small objects, heavily over-detected
        elif category == "support_pole":
            comp_nms_iou = 0.35  # dense pole arrangements
        else:
            comp_nms_iou = 0.50
        component_instances = dedupe_instances(component_instances, comp_nms_iou)

        if not component_instances:
            print(f"  [{category}] 0 components found")
            summary_rows.append({
                "image_name": image_path.name,
                "category": category,
                "component_count": 0,
                "defect_count": 0,
                "defect_types_found": "",
            })
            all_component_instances.extend(component_instances)
            continue

        all_component_instances.extend(component_instances)
        print(f"  [{category}] {len(component_instances)} component(s) found")

        category_defects: list[DefectInstance] = []

        # Stage 2: for each component, crop + detect defects
        for comp_idx, comp_inst in enumerate(component_instances, start=1):
            if comp_inst.bbox_xyxy is None:
                continue
            crop_box = clamp_crop_box(comp_inst.bbox_xyxy, width, height, args.crop_padding)
            if crop_box is None:
                continue
            crop_left, crop_top, _, _ = crop_box
            crop_img = image.crop(crop_box)

            crop_path_str = ""
            if args.export_crops:
                crops_dir.mkdir(parents=True, exist_ok=True)
                crop_path = crops_dir / image_path.stem / f"{category}_{comp_idx:04d}.jpg"
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                crop_img.convert("RGB").save(crop_path, quality=95)
                crop_path_str = str(crop_path)

            # Run defect detection on crop — one group at a time to avoid cross-prompt duplicates
            crop_tmp_path = output_dir / f"_crop_tmp_{image_path.stem}_{category}_{comp_idx}.jpg"
            crop_img.convert("RGB").save(crop_tmp_path, quality=95)

            # Get grouped prompts if available, else fall back to flat list as single group
            raw_groups = prompt_set.get("defect_prompt_groups")
            prompt_groups: list[dict[str, Any]] = cast(list[dict[str, Any]], raw_groups) if raw_groups else [
                {"type": infer_defect_type(p), "prompts": [p]} for p in defect_prompts
            ]
            # Per-category caps: binary categories (support_pole) get 1; others get 2
            per_group_cap = 1 if category in ("support_pole", "insulator") else 2
            # Per-category cross-group IoU: tighter for insulator (3 overlapping defect types)
            cross_group_iou = 0.25 if category == "insulator" else 0.35

            full_defect_instances: list[Instance] = []
            try:
                predictor.set_image(str(crop_tmp_path))
                for group in prompt_groups:
                    group_prompts: list[str] = list(group["prompts"])
                    group_type: str = str(group["type"])
                    defect_results = predictor(text=group_prompts)
                    group_instances = extract_instances(defect_results, group_prompts)
                    del defect_results
                    # Tag all instances with this group's defect type
                    tagged: list[Instance] = []
                    for inst in group_instances:
                        tagged.append(Instance(
                            mask=inst.mask,
                            bbox_xyxy=inst.bbox_xyxy,
                            score=inst.score,
                            source_prompt=f"[{group_type}] {inst.source_prompt or group_prompts[0]}",
                        ))
                    # Intra-group NMS: aggressive dedup (same defect type, same region)
                    deduped_group = dedupe_instances(tagged, 0.45)
                    # Keep at most per_group_cap per group per component to cap noise
                    full_defect_instances.extend(
                        transform_instance_to_full(i, crop_left, crop_top, width, height)
                        for i in deduped_group[:per_group_cap]
                    )
            finally:
                if crop_tmp_path.exists():
                    crop_tmp_path.unlink()

            # Cross-group dedup: remove overlapping masks across defect types
            deduped = dedupe_instances(full_defect_instances, cross_group_iou)

            for d_inst in deduped:
                defect_type = infer_defect_type(d_inst.source_prompt)
                score = d_inst.score if d_inst.score is not None else 0.0
                flags: list[str] = []

                if HAS_DEFECT_CONFIG and callable(score_defect_candidate):
                    try:
                        d_dict = {"mask": d_inst.mask, "bbox_xyxy": d_inst.bbox_xyxy, "score": d_inst.score, "source_prompt": d_inst.source_prompt, "bbox_xyxy_full": d_inst.bbox_xyxy}
                        c_dict = {"mask": comp_inst.mask, "bbox_xyxy": comp_inst.bbox_xyxy, "score": comp_inst.score, "source_prompt": comp_inst.source_prompt}
                        scored = score_defect_candidate(d_dict, c_dict, image_area)
                        if scored is not None:
                            defect_type = scored.get("defect_type_guess", defect_type)
                            score = float(d_inst.score or 0.0) + scored.get("confidence_boost", 0.0)
                            flags = scored.get("flags", flags)
                    except Exception:
                        pass

                mask_area = int(d_inst.mask.sum())
                mask_area_ratio = float(mask_area / image_area) if image_area else 0.0

                defect_inst = DefectInstance(
                    mask=d_inst.mask,
                    bbox_xyxy=d_inst.bbox_xyxy,
                    score=score,
                    source_prompt=d_inst.source_prompt,
                    component_index=comp_idx,
                    defect_type_guess=defect_type,
                    flags=flags,
                    crop_path=crop_path_str,
                )
                category_defects.append(defect_inst)

                defect_records.append({
                    "image_name": image_path.name,
                    "category": category,
                    "component_index": comp_idx,
                    "defect_type_guess": defect_type,
                    "source_prompt": d_inst.source_prompt,
                    "score": score,
                    "bbox_xyxy": d_inst.bbox_xyxy,
                    "mask_area": mask_area,
                    "mask_area_ratio": mask_area_ratio,
                    "flags": flags,
                    "crop_path": crop_path_str,
                })

        all_defect_instances.extend(category_defects)
        defect_types_found = ",".join(sorted({d.defect_type_guess for d in category_defects}))
        summary_rows.append({
            "image_name": image_path.name,
            "category": category,
            "component_count": len(component_instances),
            "defect_count": len(category_defects),
            "defect_types_found": defect_types_found,
        })
        print(f"  [{category}] {len(category_defects)} defect(s) found")

    if args.save_vis:
        vis_path = vis_dir / f"{image_path.stem}_defects.jpg"
        save_defect_visualization(image, all_component_instances, all_defect_instances, vis_path)

    return defect_records, summary_rows


def build_predictor(model_path: Path, conf: float, imgsz: int, output_dir: Path) -> Any:
    from ultralytics.models.sam import SAM3SemanticPredictor
    return SAM3SemanticPredictor(
        overrides={
            "conf": conf,
            "task": "segment",
            "mode": "predict",
            "model": str(model_path),
            "half": False,
            "save": False,
            "imgsz": imgsz,
            "project": str(output_dir),
            "name": "ultralytics_runs",
            "exist_ok": True,
        }
    )


def main() -> None:
    args = parse_args()
    model_path = require_path(args.model, "model checkpoint")
    input_dir = require_path(args.input_dir, "input directory", directory=True)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(input_dir)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise FileNotFoundError(f"no supported images found in: {input_dir}")

    valid_categories = [c for c in args.categories if c in DEFECT_PROMPT_SETS]
    unknown = [c for c in args.categories if c not in DEFECT_PROMPT_SETS]
    if unknown:
        print(f"[warn] unknown categories (no prompt set): {unknown}")
    if not valid_categories:
        raise ValueError("no valid categories to process")

    predictor = build_predictor(model_path, args.conf, args.imgsz, output_dir)

    jsonl_path = output_dir / "defect_instances.jsonl"
    summary_csv_path = output_dir / "defect_summary.csv"

    with (
        jsonl_path.open("w", encoding="utf-8") as jsonl_handle,
        summary_csv_path.open("w", encoding="utf-8", newline="") as csv_handle,
    ):
        csv_writer = csv.DictWriter(csv_handle, fieldnames=DEFECT_SUMMARY_FIELDS)
        csv_writer.writeheader()

        for index, image_path in enumerate(images, start=1):
            print(f"[{index}/{len(images)}] {image_path.name}")
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")

            try:
                defect_records, summary_rows = process_image(
                    image_path, image, predictor, valid_categories, args, output_dir
                )
            except Exception as exc:
                print(f"  [error] {image_path.name}: {exc}")
                for category in valid_categories:
                    csv_writer.writerow({
                        "image_name": image_path.name,
                        "category": category,
                        "component_count": 0,
                        "defect_count": 0,
                        "defect_types_found": f"error:{exc}",
                    })
                continue

            for record in defect_records:
                jsonl_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            for row in summary_rows:
                csv_writer.writerow({f: row.get(f, "") for f in DEFECT_SUMMARY_FIELDS})

            del image, defect_records, summary_rows
            gc.collect()

    print(f"\ncompleted {len(images)} image(s)")
    print(f"defect instances: {jsonl_path}")
    print(f"defect summary:   {summary_csv_path}")
    if args.save_vis:
        print(f"visualizations:   {output_dir / 'defect_visualizations'}")
    if args.export_crops:
        print(f"component crops:  {output_dir / 'component_crops'}")


if __name__ == "__main__":
    main()
