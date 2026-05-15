from __future__ import annotations

import argparse
import csv
import json
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_PROMPTS = [
    "insulator",
    "electrical insulator",
    "power line insulator",
    "utility pole",
    "electric pole",
    "power pole",
    "support pole",
    "support rod",
    "cable",
    "power cable",
    "wire",
    "power line",
]
REVIEW_FIELDS = [
    "image_name",
    "image_path",
    "category",
    "instance_index",
    "score",
    "bbox_xyxy",
    "mask_area",
    "mask_area_ratio",
    "review_flags",
    "mask_path",
    "crop_path",
]


@dataclass
class Instance:
    mask: np.ndarray
    bbox_xyxy: list[float] | None
    score: float | None
    source_prompt: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch segment images with Ultralytics SAM3.1 text prompts.")
    parser.add_argument("--model", required=True, help="Path to SAM3.1 checkpoint")
    parser.add_argument("--input-dir", required=True, help="Directory containing input images")
    parser.add_argument("--output-dir", default="sam31_outputs", help="Directory to write summary and optional outputs")
    parser.add_argument("--conf", type=float, default=0.10, help="Confidence threshold")
    parser.add_argument("--save", action="store_true", help="Save Ultralytics default annotated visualization images")
    parser.add_argument("--save-masks", action="store_true", help="Save mask-only visualizations without boxes or labels")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of images to process; 0 means all")
    parser.add_argument("--text", nargs="+", default=DEFAULT_PROMPTS, help="Text prompts to segment")
    parser.add_argument("--category", default="object", help="Canonical category name used in filenames and metadata")
    parser.add_argument("--export-instance-masks", action="store_true", help="Save one binary PNG per detected instance")
    parser.add_argument("--export-crops", action="store_true", help="Save one original-image crop per detected instance")
    parser.add_argument("--crop-padding", type=int, default=32, help="Pixel padding around exported instance crop bboxes")
    parser.add_argument("--instances-jsonl", default="", help="Per-instance metadata JSONL filename")
    parser.add_argument("--review-csv", default="mask_quality_review.csv", help="Mask quality review CSV filename")
    parser.add_argument("--mask-iou-nms", type=float, default=0.70, help="Mask IoU threshold for same-category deduplication")
    parser.add_argument("--min-mask-area", type=int, default=25, help="Flag masks smaller than this pixel area")
    parser.add_argument("--max-mask-area-ratio", type=float, default=0.80, help="Flag masks occupying more than this image-area ratio")
    parser.add_argument("--exemplars-json", default="", help="Optional JSON sidecar of image/category positive boxes")
    parser.add_argument("--max-visualization-masks", type=int, default=80, help="Skip per-image visualization when detections exceed this count; 0 means no limit")
    parser.add_argument("--mask-open-radius", type=int, default=1, help="Opening radius in pixels before export/crop; 0 disables")
    parser.add_argument("--mask-close-radius", type=int, default=2, help="Closing radius in pixels before export/crop; 0 disables")
    parser.add_argument("--mask-morphology-iterations", type=int, default=1, help="Opening/closing iterations before export/crop")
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
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def output_filename(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value.strip())
    return safe.strip("_") or "object"


def load_exemplars(path: str) -> dict[str, Any]:
    if not path:
        return {}
    exemplar_path = require_path(path, "exemplars json")
    with exemplar_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("exemplars JSON must be an object")
    return data


def exemplar_boxes(data: dict[str, Any], image_path: Path, category: str) -> list[list[float]]:
    if not data:
        return []
    keys = [image_path.name, image_path.stem, str(image_path)]
    candidates: list[Any] = []
    for key in keys:
        if key in data:
            candidates.append(data[key])
    if category in data and isinstance(data[category], dict):
        for key in keys:
            if key in data[category]:
                candidates.append(data[category][key])
    boxes: list[list[float]] = []
    for candidate in candidates:
        category_candidate = candidate.get(category) if isinstance(candidate, dict) else candidate
        if isinstance(category_candidate, dict):
            category_candidate = category_candidate.get("boxes") or category_candidate.get("bboxes")
        if not isinstance(category_candidate, list):
            continue
        for box in category_candidate:
            if isinstance(box, dict):
                box = [box.get("x1"), box.get("y1"), box.get("x2"), box.get("y2")]
            if isinstance(box, list) and len(box) == 4 and all(value is not None for value in box):
                try:
                    box_values = [value for value in box if value is not None]
                    boxes.append([float(value) for value in box_values])
                except (TypeError, ValueError):
                    continue
    return boxes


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
                bbox = [float(value) for value in row[:4]]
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


def apply_morphology(instances: list[Instance], open_radius: int, close_radius: int, iterations: int) -> list[Instance]:
    processed: list[Instance] = []
    for instance in instances:
        mask = morph_mask(instance.mask, open_radius, close_radius, iterations)
        bbox = bbox_from_mask(mask)
        processed.append(Instance(mask=mask, bbox_xyxy=bbox, score=instance.score, source_prompt=instance.source_prompt))
    return processed


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection = np.logical_and(left, right).sum()
    union = np.logical_or(left, right).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def dedupe_instances(instances: list[Instance], iou_threshold: float) -> list[Instance]:
    ordered = sorted(instances, key=lambda item: (item.score is not None, item.score or 0.0, int(item.mask.sum())), reverse=True)
    kept: list[Instance] = []
    for instance in ordered:
        if all(mask_iou(instance.mask, kept_instance.mask) < iou_threshold for kept_instance in kept):
            kept.append(instance)
    return kept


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


def relative_or_absolute(path: Path | None) -> str:
    if path is None:
        return ""
    return str(path)


def review_flags(instance: Instance, image_area: int, min_area: int, max_area_ratio: float) -> list[str]:
    flags: list[str] = []
    mask_area = int(instance.mask.sum())
    if mask_area == 0:
        flags.append("mask_missing")
    if instance.bbox_xyxy is None:
        flags.append("bbox_missing")
    if 0 < mask_area < min_area:
        flags.append("small_mask")
    if image_area > 0 and mask_area / image_area > max_area_ratio:
        flags.append("large_mask")
    return flags


def write_binary_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def write_crop(image: Image.Image, crop_box: tuple[int, int, int, int] | None, path: Path) -> None:
    if crop_box is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    image.crop(crop_box).convert("RGB").save(path, quality=95)

def write_mask_visualization(image: Image.Image, instances: list[Instance], path: Path) -> None:
    if not instances:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    colors = [
        (230, 25, 75, 120),
        (60, 180, 75, 120),
        (255, 225, 25, 120),
        (0, 130, 200, 120),
        (245, 130, 48, 120),
        (145, 30, 180, 120),
        (70, 240, 240, 120),
        (240, 50, 230, 120),
    ]
    transparent = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for index, instance in enumerate(instances):
        color = colors[index % len(colors)]
        alpha = Image.fromarray(instance.mask.astype(np.uint8) * color[3])
        color_layer = Image.new("RGBA", base.size, color)
        overlay.alpha_composite(Image.composite(color_layer, transparent, alpha))
    Image.alpha_composite(base, overlay).convert("RGB").save(path, quality=92)


def write_review_row(handle: Any, row: dict[str, Any]) -> None:
    writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
    writer.writerow({field: row.get(field, "") for field in REVIEW_FIELDS})


def write_summary_header(summary_path: Path, args: argparse.Namespace, model_path: Path, input_dir: Path, output_dir: Path, images: list[Path]) -> None:
    summary_lines = [
        f"model={model_path}",
        f"input_dir={input_dir}",
        f"output_dir={output_dir}",
        f"prompts={','.join(args.text)}",
        f"category={args.category}",
        f"conf={args.conf}",
        f"imgsz={args.imgsz}",
        f"save={args.save}",
        f"save_masks={args.save_masks}",
        f"export_instance_masks={args.export_instance_masks}",
        f"export_crops={args.export_crops}",
        f"mask_iou_nms={args.mask_iou_nms}",
        f"mask_open_radius={args.mask_open_radius}",
        f"mask_close_radius={args.mask_close_radius}",
        f"mask_morphology_iterations={args.mask_morphology_iterations}",
        f"limit={args.limit}",
        f"image_count={len(images)}",
        "",
    ]
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    model_path = require_path(args.model, "model checkpoint")
    input_dir = require_path(args.input_dir, "input directory", directory=True)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    category = output_filename(args.category)
    exports_enabled = args.export_instance_masks or args.export_crops
    instances_jsonl_name = args.instances_jsonl or ("instances.jsonl" if exports_enabled else "")
    exemplars = load_exemplars(args.exemplars_json)

    images = list_images(input_dir)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise FileNotFoundError(f"no supported images found in: {input_dir}")

    from ultralytics.models.sam import SAM3SemanticPredictor

    predictor = SAM3SemanticPredictor(
        overrides={
            "conf": args.conf,
            "task": "segment",
            "mode": "predict",
            "model": str(model_path),
            "half": False,
            "save": args.save,
            "imgsz": args.imgsz,
            "project": str(output_dir),
            "name": "ultralytics_runs",
            "exist_ok": True,
        }
    )

    summary_path = output_dir / "summary.txt"
    write_summary_header(summary_path, args, model_path, input_dir, output_dir, images)

    masks_dir = output_dir / "mask_visualizations"
    instance_masks_dir = output_dir / "instance_masks"
    instance_crops_dir = output_dir / "instance_crops"
    if args.save_masks:
        masks_dir.mkdir(parents=True, exist_ok=True)
    if args.export_instance_masks:
        instance_masks_dir.mkdir(parents=True, exist_ok=True)
    if args.export_crops:
        instance_crops_dir.mkdir(parents=True, exist_ok=True)

    jsonl_handle = (output_dir / instances_jsonl_name).open("w", encoding="utf-8") if instances_jsonl_name else None
    review_handle = (output_dir / args.review_csv).open("w", encoding="utf-8", newline="")
    review_writer = csv.DictWriter(review_handle, fieldnames=REVIEW_FIELDS)
    review_writer.writeheader()

    total_instances = 0
    flagged_instances = 0
    zero_detection_images = 0

    try:
        for index, image_path in enumerate(images, start=1):
            print(f"[{index}/{len(images)}] processing {image_path.name}")
            predictor.set_image(str(image_path))
            boxes = exemplar_boxes(exemplars, image_path, category)
            if boxes:
                results = predictor(bboxes=boxes)
                prompt_record = [f"exemplar_box:{len(boxes)}"]
            else:
                results = predictor(text=args.text)
                prompt_record = list(args.text)

            raw_instances = extract_instances(results, args.text)
            processed_instances = apply_morphology(
                raw_instances, args.mask_open_radius, args.mask_close_radius, args.mask_morphology_iterations
            )
            instances = dedupe_instances(processed_instances, args.mask_iou_nms)
            result_count = len(results) if results is not None else 0
            boxes_count = len(raw_instances)
            masks_count = len(instances)

            should_save_visualization = args.save_masks and results and (
                args.max_visualization_masks <= 0 or masks_count <= args.max_visualization_masks
            )

            with Image.open(image_path) as opened_image:
                image = opened_image.convert("RGB")
                width, height = image.size
                image_area = width * height
                if should_save_visualization:
                    write_mask_visualization(image, instances, masks_dir / f"{image_path.stem}_masks.jpg")

                if not instances:
                    zero_detection_images += 1
                    review_writer.writerow({
                        "image_name": image_path.name,
                        "image_path": str(image_path),
                        "category": category,
                        "instance_index": "",
                        "score": "",
                        "bbox_xyxy": "",
                        "mask_area": 0,
                        "mask_area_ratio": 0.0,
                        "review_flags": "zero_detections",
                        "mask_path": "",
                        "crop_path": "",
                    })

                for instance_index, instance in enumerate(instances, start=1):
                    mask_area = int(instance.mask.sum())
                    mask_area_ratio = float(mask_area / image_area) if image_area else 0.0
                    bbox_area = None
                    if instance.bbox_xyxy is not None:
                        x1, y1, x2, y2 = instance.bbox_xyxy
                        bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)

                    mask_path: Path | None = None
                    crop_path: Path | None = None
                    if args.export_instance_masks:
                        mask_path = instance_masks_dir / image_path.stem / f"{category}_{instance_index:04d}.png"
                        write_binary_mask(instance.mask, mask_path)
                    crop_box = clamp_crop_box(instance.bbox_xyxy, width, height, args.crop_padding)
                    if args.export_crops and crop_box is not None:
                        crop_path = instance_crops_dir / image_path.stem / f"{category}_{instance_index:04d}.jpg"
                        write_crop(image, crop_box, crop_path)

                    flags = review_flags(instance, image_area, args.min_mask_area, args.max_mask_area_ratio)
                    if flags:
                        flagged_instances += 1
                    row = {
                        "image_name": image_path.name,
                        "image_path": str(image_path),
                        "category": category,
                        "prompts": prompt_record,
                        "source_prompt": instance.source_prompt,
                        "mask_morphology": {
                            "open_radius": args.mask_open_radius,
                            "close_radius": args.mask_close_radius,
                            "iterations": args.mask_morphology_iterations,
                        },
                        "instance_index": instance_index,
                        "score": instance.score,
                        "bbox_xyxy": instance.bbox_xyxy,
                        "bbox_area": bbox_area,
                        "mask_area": mask_area,
                        "mask_area_ratio": mask_area_ratio,
                        "mask_path": relative_or_absolute(mask_path),
                        "crop_path": relative_or_absolute(crop_path),
                        "review_flags": flags,
                    }
                    if jsonl_handle is not None:
                        jsonl_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if flags:
                        review_writer.writerow({
                            field: ({
                                **row,
                                "bbox_xyxy": json.dumps(instance.bbox_xyxy),
                                "review_flags": ";".join(flags),
                            }).get(field, "")
                            for field in REVIEW_FIELDS
                        })
                    total_instances += 1

            summary_line = f"{image_path.name}\tresults={result_count}\tboxes={boxes_count}\tmasks={masks_count}"
            with summary_path.open("a", encoding="utf-8") as summary_file:
                summary_file.write(summary_line + "\n")
            del results, raw_instances, processed_instances, instances
            gc.collect()
    finally:
        if jsonl_handle is not None:
            jsonl_handle.close()
        review_handle.close()

    with summary_path.open("a", encoding="utf-8") as summary_file:
        summary_file.write("\n")
        summary_file.write(f"instance_count={total_instances}\n")
        summary_file.write(f"nonzero_image_count={len(images) - zero_detection_images}\n")
        summary_file.write(f"zero_detection_image_count={zero_detection_images}\n")
        summary_file.write(f"flagged_instance_count={flagged_instances}\n")

    run_dir = output_dir / "ultralytics_runs"
    print(f"completed {len(images)} image(s)")
    print(f"summary saved to {summary_path}")
    if jsonl_handle is not None or instances_jsonl_name:
        print(f"instances metadata saved to {output_dir / instances_jsonl_name}")
    print(f"mask quality review saved to {output_dir / args.review_csv}")
    if args.save:
        print(f"ultralytics output directory: {run_dir}")
    if args.save_masks:
        print(f"mask-only visualization directory: {masks_dir}")
    if args.export_instance_masks:
        print(f"binary instance mask directory: {instance_masks_dir}")
    if args.export_crops:
        print(f"instance crop directory: {instance_crops_dir}")


if __name__ == "__main__":
    main()
