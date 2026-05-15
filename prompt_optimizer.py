"""
Prompt engineering utilities for SAM3.1-based defect detection on power infrastructure.

Functions:
  build_prompt_ensemble  — defect-specific prompt sets (EN/ZH/both)
  merge_prompt_results   — deduplicate instances across prompt runs by mask IoU
  tile_image             — sliding-window crops of a large image
  untile_instances       — transform crop-local coords back to full-image coords
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Prompt catalogue
# ---------------------------------------------------------------------------

_PROMPTS: dict[str, dict[str, dict[str, list[str]]]] = {
    "insulator": {
        "crack": {
            "en": [
                "cracked insulator",
                "insulator crack",
                "fractured insulator disc",
                "insulator with surface crack",
                "hairline crack on insulator",
            ],
            "zh": [
                "绝缘子裂缝",
                "绝缘子表面裂纹",
            ],
        },
        "chip": {
            "en": [
                "chipped insulator",
                "missing corner insulator",
                "broken insulator edge",
                "insulator with chip",
                "damaged insulator corner",
            ],
            "zh": [
                "绝缘子缺角",
                "绝缘子破损边缘",
            ],
        },
        "damage": {
            "en": [
                "damaged insulator",
                "broken insulator",
                "shattered insulator disc",
                "insulator with damage",
                "deteriorated insulator",
            ],
            "zh": [
                "绝缘子破损",
                "破碎绝缘子",
            ],
        },
    },
    "power_line": {
        "broken_strand": {
            "en": [
                "broken wire strand",
                "broken conductor strand",
                "snapped wire",
                "broken cable strand",
                "wire break",
            ],
            "zh": [
                "断股",
                "导线断裂",
            ],
        },
        "scattered_strand": {
            "en": [
                "frayed wire",
                "scattered strands",
                "loose wire strands",
                "unraveled cable",
                "wire strand separation",
            ],
            "zh": [
                "散股",
                "导线松散",
            ],
        },
    },
    "utility_pole": {
        "damage": {
            "en": [
                "damaged pole surface",
                "broken power pole",
                "deteriorated utility pole",
                "pole surface damage",
                "spalling concrete pole",
            ],
            "zh": [
                "电线杆破损",
                "电线杆损坏",
            ],
        },
        "fracture": {
            "en": [
                "fractured utility pole",
                "broken power pole",
                "snapped pole",
                "pole fracture",
                "collapsed utility pole",
            ],
            "zh": [
                "电线杆断裂",
                "电线杆折断",
            ],
        },
        "crack": {
            "en": [
                "cracked pole",
                "pole with crack",
                "utility pole crack",
                "hairline crack on pole",
                "concrete pole crack",
            ],
            "zh": [
                "电线杆裂缝",
                "电线杆裂纹",
            ],
        },
    },
    "support_pole": {
        "slip": {
            "en": [
                "slipped support",
                "displaced crossarm",
                "loose pole fitting",
                "misaligned support rod",
                "detached crossarm support",
            ],
            "zh": [
                "支撑杆滑脱",
                "横担脱落",
            ],
        },
    },
}


def build_prompt_ensemble(
    category: str,
    defect_type: str | None = None,
    lang: str = "both",
) -> list[str]:
    """Return prompt strings for a category/defect combination.

    Args:
        category: One of "insulator", "power_line", "utility_pole", "support_pole".
        defect_type: Specific defect key within the category, or None for all.
        lang: "en" (English only), "zh" (Chinese only), or "both".

    Returns:
        Deduplicated list of prompt strings in the requested language(s).
    """
    if category not in _PROMPTS:
        raise ValueError(f"unknown category {category!r}; expected one of {list(_PROMPTS)}")

    cat_map = _PROMPTS[category]

    if defect_type is not None:
        if defect_type not in cat_map:
            raise ValueError(
                f"unknown defect_type {defect_type!r} for category {category!r}; "
                f"expected one of {list(cat_map)}"
            )
        defect_keys = [defect_type]
    else:
        defect_keys = list(cat_map)

    seen: set[str] = set()
    result: list[str] = []
    for key in defect_keys:
        lang_map = cat_map[key]
        candidates: list[str] = []
        if lang in ("en", "both"):
            candidates.extend(lang_map.get("en", []))
        if lang in ("zh", "both"):
            candidates.extend(lang_map.get("zh", []))
        for prompt in candidates:
            if prompt not in seen:
                seen.add(prompt)
                result.append(prompt)
    return result


# ---------------------------------------------------------------------------
# Mask IoU helpers
# ---------------------------------------------------------------------------

def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU between two boolean mask arrays of the same shape."""
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


# ---------------------------------------------------------------------------
# Merge multi-prompt results
# ---------------------------------------------------------------------------

def merge_prompt_results(
    instances_list: list[list[dict[str, Any]]],
    iou_threshold: float = 0.60,
) -> list[dict[str, Any]]:
    """Flatten and deduplicate instances from multiple prompt runs.

    Args:
        instances_list: One list per prompt run; each element is a dict with keys:
            mask (np.ndarray bool), bbox_xyxy (list[float]), score (float),
            source_prompt (str).
        iou_threshold: Mask IoU above which two instances are considered duplicates.
            The higher-scoring instance is kept.

    Returns:
        Deduplicated list of instance dicts, sorted descending by score.
    """
    flat: list[dict[str, Any]] = [inst for run in instances_list for inst in run]

    flat.sort(
        key=lambda x: (
            x.get("score") is not None,
            float(x["score"]) if x.get("score") is not None else 0.0,
            int(x["mask"].sum()) if x.get("mask") is not None else 0,
        ),
        reverse=True,
    )

    kept: list[dict[str, Any]] = []
    for candidate in flat:
        mask_c = candidate.get("mask")
        if mask_c is None:
            kept.append(candidate)
            continue
        duplicate = False
        for existing in kept:
            mask_e = existing.get("mask")
            if mask_e is None:
                continue
            if mask_c.shape == mask_e.shape and _mask_iou(mask_c, mask_e) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


# ---------------------------------------------------------------------------
# Image tiling
# ---------------------------------------------------------------------------

def tile_image(
    image_path: str | Path,
    tile_size: int = 640,
    overlap: int = 128,
) -> list[tuple[Image.Image, int, int]]:
    """Slide a window over a large image and return crops with their offsets.

    Args:
        image_path: Path to the source image file.
        tile_size: Width and height of each square crop in pixels.
        overlap: Overlap between adjacent tiles in pixels.

    Returns:
        List of (pil_image, x_offset, y_offset) tuples where x_offset and
        y_offset are the top-left corner coordinates in the full image.
    """
    image = Image.open(image_path).convert("RGB")
    full_w, full_h = image.size
    stride = tile_size - overlap
    if stride <= 0:
        raise ValueError(f"overlap ({overlap}) must be less than tile_size ({tile_size})")

    tiles: list[tuple[Image.Image, int, int]] = []
    y = 0
    while y < full_h:
        x = 0
        while x < full_w:
            x2 = min(x + tile_size, full_w)
            y2 = min(y + tile_size, full_h)
            crop = image.crop((x, y, x2, y2))
            # Pad to tile_size if the crop is smaller (edge tiles)
            if crop.width < tile_size or crop.height < tile_size:
                padded = Image.new("RGB", (tile_size, tile_size), (0, 0, 0))
                padded.paste(crop, (0, 0))
                crop = padded
            tiles.append((crop, x, y))
            x += stride
        y += stride
    return tiles


# ---------------------------------------------------------------------------
# Untile instances
# ---------------------------------------------------------------------------

def untile_instances(
    instances: list[dict[str, Any]],
    x_offset: int,
    y_offset: int,
    full_w: int,
    full_h: int,
) -> list[dict[str, Any]]:
    """Transform crop-local instance coordinates to full-image coordinates.

    Args:
        instances: Instance dicts with crop-local mask and bbox_xyxy.
        x_offset: Left edge of the crop in the full image (pixels).
        y_offset: Top edge of the crop in the full image (pixels).
        full_w: Width of the full image in pixels.
        full_h: Height of the full image in pixels.

    Returns:
        New list of instance dicts with full-image coordinates. The original
        dicts are not modified.
    """
    result: list[dict[str, Any]] = []
    for inst in instances:
        new_inst = dict(inst)

        # Translate bbox
        bbox = inst.get("bbox_xyxy")
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            new_inst["bbox_xyxy"] = [
                x1 + x_offset,
                y1 + y_offset,
                x2 + x_offset,
                y2 + y_offset,
            ]

        # Embed crop-local mask into full-image canvas
        mask = inst.get("mask")
        if mask is not None:
            tile_h, tile_w = mask.shape[:2]
            canvas = np.zeros((full_h, full_w), dtype=bool)
            dst_x2 = min(x_offset + tile_w, full_w)
            dst_y2 = min(y_offset + tile_h, full_h)
            src_w = dst_x2 - x_offset
            src_h = dst_y2 - y_offset
            if src_w > 0 and src_h > 0:
                canvas[y_offset:dst_y2, x_offset:dst_x2] = mask[:src_h, :src_w].astype(bool)
            new_inst["mask"] = canvas

        result.append(new_inst)
    return result
