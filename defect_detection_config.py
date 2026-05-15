from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image


DEFECT_PROMPT_SETS: dict[str, dict[str, Any]] = {
    "insulator": {
        "component_prompts": [
            "insulator",
            "electrical insulator",
            "power line insulator",
        ],
        # Each group = one defect type; SAM3 runs once per group with the best prompt.
        # Only the representative prompt (index 0) is sent to avoid cross-prompt duplicates.
        "defect_prompt_groups": [
            {"type": "crack",   "prompts": ["cracked insulator", "insulator with crack"]},
            {"type": "chip",    "prompts": ["chipped insulator"]},
            {"type": "damage",  "prompts": ["broken insulator disc", "damaged insulator"]},
        ],
    },
    "power_line": {
        "component_prompts": [
            "power line",
            "power cable",
            "conductor wire",
        ],
        "defect_prompt_groups": [
            {"type": "broken_strand",    "prompts": ["broken wire strand", "broken conductor strand"]},
            {"type": "scattered_strand", "prompts": ["scattered wire strands", "frayed cable"]},
        ],
    },
    "utility_pole": {
        "component_prompts": [
            "utility pole",
            "electric pole",
            "power pole",
        ],
        "defect_prompt_groups": [
            {"type": "crack",    "prompts": ["cracked utility pole", "pole with crack"]},
            {"type": "fracture", "prompts": ["fractured pole", "broken utility pole"]},
            {"type": "damage",   "prompts": ["damaged power pole"]},
        ],
    },
    "support_pole": {
        "component_prompts": [
            "support pole",
            "support rod",
            "crossarm support",
        ],
        "defect_prompt_groups": [
            {"type": "slip", "prompts": ["displaced support rod", "slipped crossarm support"]},
        ],
    },
}

# Flat defect_prompts list for backward compatibility
for _cfg in DEFECT_PROMPT_SETS.values():
    _cfg["defect_prompts"] = [
        p for g in _cfg["defect_prompt_groups"] for p in g["prompts"]
    ]


@dataclass
class Instance:
    mask: np.ndarray
    bbox_xyxy: list[float] | None
    score: float | None
    source_prompt: str | None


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


def _clamp_crop_box(
    bbox: list[float], width: int, height: int, padding: int
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = bbox
    left = max(0, int(np.floor(x1)) - padding)
    top = max(0, int(np.floor(y1)) - padding)
    right = min(width, int(np.ceil(x2)) + padding)
    bottom = min(height, int(np.ceil(y2)) + padding)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


class TwoStageDefectDetector:
    def run_two_stage(
        self,
        predictor: Any,
        image_path: str,
        category: str,
        conf: float,
        defect_conf: float,
        imgsz: int,
        crop_padding: int = 48,
    ) -> dict[str, list[dict[str, Any]]]:
        prompt_set = DEFECT_PROMPT_SETS.get(category)
        if prompt_set is None:
            raise ValueError(f"unknown category: {category!r}")

        component_prompts = prompt_set["component_prompts"]
        defect_prompts = prompt_set["defect_prompts"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")
        width, height = image.size

        # Stage 1: locate components at full resolution
        predictor.overrides["conf"] = conf
        predictor.overrides["imgsz"] = imgsz
        predictor.set_image(image_path)
        results = predictor(text=component_prompts)
        raw_components = extract_instances(results, component_prompts)

        component_instances: list[dict[str, Any]] = []
        for inst in raw_components:
            component_instances.append({
                "mask": inst.mask,
                "bbox_xyxy": inst.bbox_xyxy,
                "score": inst.score,
                "source_prompt": inst.source_prompt,
            })

        defect_instances: list[dict[str, Any]] = []

        # Stage 2: crop each component region and detect defects
        for comp_idx, comp in enumerate(component_instances):
            bbox = comp["bbox_xyxy"]
            if bbox is None:
                continue
            crop_box = _clamp_crop_box(bbox, width, height, crop_padding)
            if crop_box is None:
                continue

            crop_left, crop_top, crop_right, crop_bottom = crop_box
            crop_img = image.crop(crop_box)

            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                crop_img.save(tmp_path, quality=95)
                predictor.overrides["conf"] = defect_conf
                predictor.set_image(tmp_path)
                defect_results = predictor(text=defect_prompts)
                raw_defects = extract_instances(defect_results, defect_prompts)
            finally:
                os.unlink(tmp_path)

            crop_w = crop_right - crop_left
            crop_h = crop_bottom - crop_top

            for defect in raw_defects:
                # Transform bbox from crop space to full-image space
                crop_bbox = defect.bbox_xyxy
                if crop_bbox is not None:
                    dx1, dy1, dx2, dy2 = crop_bbox
                    full_bbox = [
                        dx1 + crop_left,
                        dy1 + crop_top,
                        dx2 + crop_left,
                        dy2 + crop_top,
                    ]
                else:
                    full_bbox = None

                # Transform mask from crop space to full-image space
                crop_mask = defect.mask
                if crop_mask.shape != (crop_h, crop_w):
                    pil_mask = Image.fromarray(crop_mask.astype(np.uint8) * 255)
                    pil_mask = pil_mask.resize((crop_w, crop_h), Image.Resampling.NEAREST)
                    crop_mask = np.asarray(pil_mask) > 127

                full_mask = np.zeros((height, width), dtype=bool)
                full_mask[crop_top:crop_bottom, crop_left:crop_right] = crop_mask

                defect_instances.append({
                    "mask": full_mask,
                    "bbox_xyxy": full_bbox,
                    "score": defect.score,
                    "source_prompt": defect.source_prompt,
                    "component_index": comp_idx,
                    "bbox_xyxy_full": full_bbox,
                })

        return {
            "component_instances": component_instances,
            "defect_instances": defect_instances,
        }


# Keyword sets for defect type inference
_DEFECT_TYPE_KEYWORDS: list[tuple[str, list[str]]] = [
    ("crack", ["crack", "cracked", "fracture", "fractured"]),
    ("chip", ["chip", "chipped", "missing corner"]),
    ("broken_strand", ["broken wire", "broken conductor", "broken strand"]),
    ("scattered_strands", ["scattered", "frayed", "loose wire", "loose strand"]),
    ("damage", ["damage", "damaged", "broken insulator", "broken utility", "broken power"]),
    ("slip", ["displaced", "slipped", "misaligned", "loose support"]),
]


def score_defect_candidate(
    defect_instance: dict[str, Any],
    component_instance: dict[str, Any],
    image_area: int,
) -> dict[str, Any]:
    source = (defect_instance.get("source_prompt") or "").lower()

    defect_type_guess = "unknown"
    for type_name, keywords in _DEFECT_TYPE_KEYWORDS:
        if any(kw in source for kw in keywords):
            defect_type_guess = type_name
            break

    # Confidence boost if defect centroid is inside component bbox
    confidence_boost = 0.0
    defect_mask: np.ndarray | None = defect_instance.get("mask")
    comp_bbox = component_instance.get("bbox_xyxy")
    if defect_mask is not None and comp_bbox is not None:
        ys, xs = np.where(defect_mask)
        if len(xs) > 0:
            cx = float(xs.mean())
            cy = float(ys.mean())
            bx1, by1, bx2, by2 = comp_bbox
            if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                confidence_boost = 0.05

    flags: list[str] = []
    if image_area > 0 and defect_mask is not None:
        mask_area = int(defect_mask.sum())
        if mask_area / image_area > 0.30:
            flags.append("large_defect")
    defect_full_bbox = defect_instance.get("bbox_xyxy_full") or defect_instance.get("bbox_xyxy")
    if defect_full_bbox is not None and comp_bbox is not None:
        dx1, dy1, dx2, dy2 = defect_full_bbox
        bx1, by1, bx2, by2 = comp_bbox
        # Check overlap
        overlap_x = dx1 < bx2 and dx2 > bx1
        overlap_y = dy1 < by2 and dy2 > by1
        if not (overlap_x and overlap_y):
            flags.append("outside_component")

    return {
        "defect_type_guess": defect_type_guess,
        "confidence_boost": confidence_boost,
        "flags": flags,
    }
