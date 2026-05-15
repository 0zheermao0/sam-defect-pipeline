"""
SAM3 + Gemma-4 two-stage defect detection pipeline with optional RAG.

Stage 1: SAM3 segments component instances (insulator, power_line, etc.)
Stage 2: Gemma-4 VLM initial judgment (YES/NO + defect code + confidence)
Stage 3 (optional RAG): retrieve similar known patches from knowledge base,
         build second-pass prompt with examples, Gemma gives final verdict
Output:  Annotated image — green=normal, orange=peer-advisory, red=defective
         Labels show: 设备-缺陷类型-置信度
"""
from __future__ import annotations

import argparse
import csv
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Defect type definitions per category
# ---------------------------------------------------------------------------
# Each category has a list of named defect types.
# Gemma is asked to classify into one of these types (or NONE).
# The defect_type_code is what appears in the bbox label.
# ---------------------------------------------------------------------------

# DefectType: (code, chinese_name, description_for_model)
DEFECT_TYPES: dict[str, list[tuple[str, str, str]]] = {
    "insulator": [
        ("裂缝",    "裂缝/断裂",  "A clearly visible crack, fracture line, or break in an insulator disc or its ceramic/glass body"),
        ("缺角",    "缺角/破损",  "A disc that has a chipped edge, missing piece, or is visibly broken apart"),
        ("闪络",    "闪络痕迹",   "Black burn marks, carbon tracks, or electrical flashover damage on the insulator surface"),
    ],
    "power_line": [
        ("断股",    "断股",       "One or more wire strands visibly broken and hanging loose or completely separated from the main cable"),
        ("散股",    "散股",       "Multiple wire strands splayed outward from the cable body, fanning or fraying away from the bundle"),
    ],
    "utility_pole": [
        ("裂缝",    "裂缝/断裂",  "A clearly visible crack or fracture line running through the concrete or wood of the pole body"),
        ("破损",    "破损/脱落",  "A section of concrete spalling off, chunks missing, or the pole visibly split or broken apart"),
        ("弯曲",    "弯曲变形",   "The pole is visibly buckled or bent beyond normal installation angle due to structural failure"),
    ],
    "support_pole": [
        ("滑脱",    "滑脱",       "The support rod has slid OUT of its clamp or bracket — rod end visibly beyond clamp with a gap"),
        ("松动",    "松动脱落",   "The rod is hanging loose, clearly not held by its clamp, or clamp hardware is missing/detached"),
    ],
}

# ---------------------------------------------------------------------------
# Category config: what to segment and what defects to look for
# ---------------------------------------------------------------------------

def _build_defect_question(category: str) -> str:
    """
    Build a two-part defect detection prompt for Gemma.
    Part 1: Binary YES/NO detection (proven to work well)
    Part 2: If YES, classify defect type and confidence
    Gemma is asked to answer both in one response.
    """
    if category == "insulator":
        return (
            "You are a power infrastructure inspector examining an insulator crop from a drone image.\n"
            "Your first word MUST be YES or NO.\n"
            "\n"
            "Say YES if you can see:\n"
            "  - A clearly visible crack, fracture line, or break in an insulator disc or fitting\n"
            "  - A disc that is visibly broken apart, has a piece missing, or has a chipped edge\n"
            "  - Black burn marks or electrical flashover damage on the insulator surface\n"
            "\n"
            "Say NO if the image only shows:\n"
            "  - Discoloration, dirt, dust, or grey/brown weathering stains (very common, not a defect)\n"
            "  - Minor surface marks or oxidation without structural damage\n"
            "  - Blurry or unclear image where damage cannot be confirmed\n"
            "\n"
            "If YES: reply as  YES [裂缝|缺角|闪络] [HIGH|MED]: <one sentence>\n"
            "  裂缝=crack/fracture  缺角=chipped/missing piece  闪络=burn marks\n"
            "  HIGH=clearly visible  MED=likely but uncertain\n"
            "If NO: reply as  NO: <one sentence>"
        )
    elif category == "power_line":
        return (
            "You are a power infrastructure inspector examining a conductor wire crop from a drone image.\n"
            "Your first word MUST be YES or NO.\n"
            "\n"
            "Look carefully at the wire bundle. Is there a wire strand that has physically broken away "
            "from the bundle — sticking out, hanging loose, or splayed away from the main cable?\n"
            "\n"
            "Say YES only if you see a strand that is CLEARLY separated and protruding away from the "
            "main cable body (not just the normal surface texture of the cable).\n"
            "\n"
            "Say NO if the cable surface looks uniform and intact, even if it appears twisted or "
            "has surface discoloration.\n"
            "\n"
            "If YES: reply as  YES [断股|散股] [HIGH|MED]: <one sentence>\n"
            "  断股=broken strand hanging loose  散股=multiple strands splayed/fraying\n"
            "  HIGH=clearly visible  MED=likely but partially obscured\n"
            "If NO: reply as  NO: <one sentence describing what you actually see>"
        )
    elif category == "utility_pole":
        return (
            "You are a power infrastructure inspector examining a utility pole crop from a drone image.\n"
            "Your first word MUST be YES or NO.\n"
            "\n"
            "Say YES if you can see:\n"
            "  - A clearly visible crack or fracture line running through the concrete or wood of the pole\n"
            "  - A section of the pole that is visibly broken, split, or spalling (concrete chunks falling off)\n"
            "  - The pole is visibly buckled or bent from structural failure\n"
            "\n"
            "Say NO if the image shows:\n"
            "  - Surface weathering, rust stains, paint peeling, or normal aging\n"
            "  - Vegetation, moss, or bird droppings on the surface\n"
            "  - Blurry image where structural details cannot be confirmed\n"
            "\n"
            "If YES: reply as  YES [裂缝|破损|弯曲] [HIGH|MED]: <one sentence>\n"
            "  裂缝=crack/fracture  破损=spalling/missing chunks  弯曲=buckled/bent\n"
            "  HIGH=clearly visible  MED=suspected but uncertain\n"
            "If NO: reply as  NO: <one sentence>"
        )
    elif category == "support_pole":
        return (
            "You are a power infrastructure inspector examining a support rod crop from a drone image.\n"
            "Your first word MUST be YES or NO.\n"
            "\n"
            "A support rod slip defect means the rod has slid OUT of its clamp or bracket — "
            "there is a visible gap showing the rod end has moved beyond its intended position.\n"
            "\n"
            "Say YES if you can see:\n"
            "  - The rod end has clearly slipped out of or beyond its clamp, leaving a visible gap\n"
            "  - The rod is hanging loose with no visible clamp holding it\n"
            "\n"
            "Say NO if the image shows:\n"
            "  - A rod that is angled or diagonal — this is the normal installed position\n"
            "  - A rod fully seated in its clamp, even if at an angle\n"
            "  - Blurry image where the mounting point cannot be clearly assessed\n"
            "\n"
            "If YES: reply as  YES [滑脱|松动] [HIGH|MED]: <one sentence>\n"
            "  滑脱=rod slipped beyond clamp  松动=rod loose/clamp detached\n"
            "  HIGH=clearly visible  MED=possibly slipped but uncertain\n"
            "If NO: reply as  NO: <one sentence>"
        )
    else:
        dtypes = DEFECT_TYPES.get(category, [])
        code_list = "|".join(dt[0] for dt in dtypes)
        return (
            f"You are inspecting a {category} component from a drone image.\n"
            f"Your first word MUST be YES or NO.\n"
            f"If YES: reply as  YES [{code_list}] [HIGH|MED]: <one sentence>\n"
            f"If NO: reply as  NO: <one sentence>"
        )


def _build_scene_question(category: str) -> str:
    """Scene-level structural damage question for full-image pass."""
    if category == "utility_pole":
        return (
            "You are inspecting a full drone image of power infrastructure.\n"
            "Scan ALL utility poles visible in the scene.\n"
            "Your first word MUST be YES or NO.\n"
            "\n"
            "Say YES ONLY if you can see a pole that is:\n"
            "  - Broken in two or snapped off at the base\n"
            "  - Catastrophically buckled or collapsed\n"
            "  - Completely missing where support hardware exists\n"
            "\n"
            "Say NO for: normal tilting, weathering, surface damage, or if no poles are visible.\n"
            "\n"
            "If YES: reply as  YES [破损|弯曲] [HIGH|MED]: <one sentence>\n"
            "If NO: reply as  NO: <one sentence>"
        )
    elif category == "insulator":
        return (
            "You are inspecting a full drone image of power infrastructure.\n"
            "Scan ALL insulator strings visible in the scene.\n"
            "Your first word MUST be YES or NO.\n"
            "\n"
            "Say YES ONLY if you can see an insulator string that is:\n"
            "  - Completely shattered or missing entirely\n"
            "  - Catastrophically damaged affecting the whole string\n"
            "  - Clearly broken causing the conductor to sag dangerously\n"
            "\n"
            "Say NO for: individual disc damage, surface marks, or normal wear.\n"
            "\n"
            "If YES: reply as  YES [裂缝|缺角] [HIGH|MED]: <one sentence>\n"
            "If NO: reply as  NO: <one sentence>"
        )
    else:
        return (
            f"Inspect this full drone image for any {category} showing catastrophic structural failure.\n"
            "Your first word MUST be YES or NO.\n"
            "If YES: reply as  YES [CODE] [HIGH|MED]: <one sentence>\n"
            "If NO: reply as  NO: <one sentence>"
        )


CATEGORY_CONFIG: dict[str, dict[str, Any]] = {
    "insulator": {
        "component_prompts": [
            "insulator", "electrical insulator", "power line insulator",
            "string insulator", "disc insulator", "suspension insulator",
            "porcelain insulator", "glass insulator", "composite insulator",
            "insulator string", "insulator cap",
        ],
        "defect_question": _build_defect_question("insulator"),
    },
    "power_line": {
        "component_prompts": [
            "power line", "power cable", "conductor wire", "overhead wire",
            "transmission line", "high voltage wire", "electrical cable",
            "wire strand", "conductor cable", "aerial cable",
        ],
        "defect_question": _build_defect_question("power_line"),
    },
    "utility_pole": {
        "component_prompts": [
            "utility pole", "electric pole", "power pole",
            "telephone pole", "wooden pole", "concrete pole",
            "transmission tower", "power tower", "electric tower",
            "lattice tower", "steel pole",
        ],
        "defect_question": _build_defect_question("utility_pole"),
    },
    "support_pole": {
        "component_prompts": [
            "support pole", "support rod", "crossarm support",
            "crossarm", "cross arm", "horizontal arm",
            "pole crossarm", "T-bar", "pole bracket",
            "strain insulator", "dead-end fitting",
        ],
        "defect_question": _build_defect_question("support_pole"),
    },
}

# Per-category component NMS IoU thresholds (higher = more aggressive dedup)
COMP_NMS_IOU: dict[str, float] = {
    "insulator": 0.25,
    "support_pole": 0.30,
    "power_line": 0.40,
    "utility_pole": 0.40,
}

# Categories that support scene-level structural check (方案三)
SCENE_CHECK_CATEGORIES = {"utility_pole", "insulator"}

# Fixed colors: green=normal, red=defective, orange=peer advisory
COLOR_NORMAL = (50, 205, 50)      # lime green
COLOR_DEFECT = (220, 50, 50)      # red
COLOR_PEER   = (255, 165, 0)      # orange

# ---------------------------------------------------------------------------
# SAM3 helpers (reused from existing codebase)
# ---------------------------------------------------------------------------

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
    for idx, mask in enumerate(masks):
        bbox: list[float] | None = None
        score: float | None = None
        source_prompt: str | None = None
        if boxes_array is not None and idx < len(boxes_array):
            row = boxes_array[idx]
            if len(row) >= 4:
                bbox = [float(v) for v in row[:4]]
            if len(row) >= 5:
                score = float(row[4])
            if len(row) >= 6:
                cls_idx = int(row[5])
                if 0 <= cls_idx < len(prompts):
                    source_prompt = prompts[cls_idx]
        if bbox is None:
            bbox = bbox_from_mask(mask)
        instances.append(Instance(mask=mask, bbox_xyxy=bbox, score=score, source_prompt=source_prompt))
    return instances


def bbox_from_mask(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def dedupe_instances(instances: list[Instance], iou_threshold: float) -> list[Instance]:
    ordered = sorted(
        instances,
        key=lambda i: (i.score is not None, i.score or 0.0, int(i.mask.sum())),
        reverse=True,
    )
    kept: list[Instance] = []
    for inst in ordered:
        if all(mask_iou(inst.mask, k.mask) < iou_threshold for k in kept):
            kept.append(inst)
    return kept


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def _bbox_area(bbox: list[float]) -> float:
    return max(bbox[2] - bbox[0], 1.0) * max(bbox[3] - bbox[1], 1.0)


def _bbox_ratio(bbox: list[float]) -> float:
    w = max(bbox[2] - bbox[0], 1.0)
    h = max(bbox[3] - bbox[1], 1.0)
    return w / h


def peer_anomaly_flags(instances: list[Instance], k: int = 5) -> list[bool]:
    """
    Spatial k-nearest peer comparison.
    For each instance, find the k spatially nearest neighbours with similar area
    (within 3x area ratio). Compare area and aspect ratio against those peers only.
    An instance is flagged anomalous only if it differs significantly from its
    local neighbours — preventing style/type variation across the scene from
    inflating false positives.
    Requires at least 3 instances total.
    """
    n = len(instances)
    if n < 3:
        return [False] * n

    bboxes = []
    for inst in instances:
        if inst.bbox_xyxy is not None:
            bboxes.append(inst.bbox_xyxy)
        else:
            bboxes.append([0.0, 0.0, 1.0, 1.0])

    centers = [_bbox_center(b) for b in bboxes]
    areas = [_bbox_area(b) for b in bboxes]
    ratios = [_bbox_ratio(b) for b in bboxes]

    flags = []
    for i in range(n):
        cx, cy = centers[i]
        ai = areas[i]

        # Find k nearest by Euclidean center distance, area within 3x
        dists = []
        for j in range(n):
            if j == i:
                continue
            aj = areas[j]
            if aj <= 0 or ai <= 0:
                continue
            area_ratio = max(ai / aj, aj / ai)
            if area_ratio > 3.0:
                continue  # too different in size, skip
            dx = centers[j][0] - cx
            dy = centers[j][1] - cy
            dists.append((dx * dx + dy * dy, j))

        dists.sort()
        neighbours = [j for _, j in dists[: k]]

        if len(neighbours) < 2:
            flags.append(False)
            continue

        peer_areas = np.array([areas[j] for j in neighbours])
        peer_ratios = np.array([ratios[j] for j in neighbours])
        pa_mean, pa_std = peer_areas.mean(), peer_areas.std()
        pr_mean, pr_std = peer_ratios.mean(), peer_ratios.std()

        area_z = abs(areas[i] - pa_mean) / (pa_std + 1e-6)
        ratio_z = abs(ratios[i] - pr_mean) / (pr_std + 1e-6)
        flags.append(bool(area_z > 2.2 or ratio_z > 2.5))

    return flags


def is_valid_wire_instance(inst: Instance) -> bool:
    """Filter out non-wire false detections by aspect ratio and area."""
    if inst.bbox_xyxy is None:
        return False
    x1, y1, x2, y2 = inst.bbox_xyxy
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    ratio = max(w, h) / min(w, h)
    # Wires are elongated: aspect ratio >= 2.5; reject near-square blobs
    if ratio < 2.5:
        return False
    # Reject tiny detections (likely noise)
    if w * h < 200:
        return False
    return True


def clamp_crop_box(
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


# ---------------------------------------------------------------------------
# Gemma-4 VLM judge
# ---------------------------------------------------------------------------

class GemmaDefectJudge:
    def __init__(self, model_path: str = "mlx-community/gemma-4-e4b-it-4bit") -> None:
        print(f"Loading Gemma-4 VLM from {model_path} ...")
        from mlx_vlm import load
        from mlx_vlm.utils import load_config
        self.config = load_config(model_path)
        self.model, self.processor = load(model_path)
        self.model_path = model_path
        print("Gemma-4 loaded.")

    def judge(self, crop_image: Image.Image, question: str, max_tokens: int = 128) -> str:
        """Returns the model's response string for the given image crop and question."""
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        prompt = apply_chat_template(
            self.processor,
            self.config,
            question,
            num_images=1,
        )
        # mlx_vlm.generate requires an image file path, not a PIL object
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            crop_image.convert("RGB").save(tmp_path, quality=92)
            result = generate(  # type: ignore[arg-type, call-arg]
                self.model,
                self.processor,  # type: ignore[arg-type]
                prompt,  # type: ignore[arg-type]
                image=tmp_path,
                max_tokens=max_tokens,
                verbose=False,
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        text = result.text if hasattr(result, "text") else str(result)
        return text.strip()

    def parse_response(self, response: str, category: str) -> tuple[bool, str, str]:
        """
        Parse two-part Gemma response:
          YES [CODE] [HIGH|MED]: <desc>   → (True, code, conf)
          NO: <desc>                      → (False, '', '')
        Falls back to scanning for known defect codes in first 60 chars.
        """
        text = response.strip()
        known = [dt[0] for dt in DEFECT_TYPES.get(category, [])]

        # Fast path: leading NO
        if re.match(r'^NO[\s:,\.]', text, re.IGNORECASE):
            return False, "", ""

        # Primary: YES [CODE] [HIGH|MED]: ...
        # Handles: "YES 断股 HIGH: ..." or "YES [断股] HIGH: ..." or "YES 断股 MED: ..."
        m = re.match(r'^YES\s+\[?(\S+?)\]?\s+(HIGH|MED)\s*[:\-]', text, re.IGNORECASE)
        if m:
            code_raw = m.group(1)
            conf = m.group(2).upper()
            # Validate against known codes
            for code in known:
                if code in code_raw or code_raw in code:
                    return True, code, conf
            # Unknown code but YES — use first known code as fallback
            if known:
                return True, known[0], conf
            return True, code_raw, conf

        # Secondary: bare YES without code format
        if re.match(r'^YES[\s:,\.]', text, re.IGNORECASE):
            # Try to find a code in first 60 chars
            head = text[:60]
            for code in known:
                if code in head:
                    conf = "HIGH" if re.search(r'\bHIGH\b', head, re.IGNORECASE) else "MED"
                    return True, code, conf
            # YES but no recognizable code
            return True, "", "MED"

        # Fallback: scan for known defect codes in first 60 chars
        head = text[:60]
        if "NONE" not in head.upper()[:15]:
            for code in known:
                if code in head:
                    conf = "HIGH" if re.search(r'\bHIGH\b', head, re.IGNORECASE) else "MED"
                    return True, code, conf

        return False, "", ""

    def is_defective(self, response: str) -> bool:
        """Legacy helper kept for backward compatibility."""
        head = response.strip().upper()[:40]
        return "YES" in head

    def judge_with_rag(
        self,
        crop_image: Image.Image,
        category: str,
        initial_response: str,
        rag_results: list[dict],
        max_tokens: int = 128,
    ) -> str:
        """
        Second-pass RAG-augmented judgment.
        Builds a prompt showing similar known patches (as reference images in a
        multi-image call) and asks Gemma to reconsider its initial verdict.

        Returns the final response string (same format as judge()).
        """
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        if not rag_results:
            return initial_response

        # Build the RAG context text describing retrieved examples
        examples_text = []
        for i, r in enumerate(rag_results, 1):
            label_zh = {"normal": "正常", "defective": "缺陷"}.get(r["label"], r["label"])
            code_part = f"({r['defect_code']})" if r.get("defect_code") else ""
            sim_pct = int(r["similarity"] * 100)
            examples_text.append(
                f"参考{i}: 已知{label_zh}{code_part}，相似度{sim_pct}%"
                + (f"，说明: {r['notes']}" if r.get("notes") else "")
            )

        device_name = {
            "insulator": "绝缘子", "power_line": "导线",
            "utility_pole": "电线杆", "support_pole": "支撑杆",
        }.get(category, category)

        known_defective = [r for r in rag_results if r["label"] == "defective"]
        known_normal = [r for r in rag_results if r["label"] == "normal"]

        rag_prompt = (
            f"你是电力设施巡检专家，正在复核一张{device_name}检测结果。\n"
            f"\n"
            f"初步AI判断: {initial_response[:120]}\n"
            f"\n"
            f"知识库检索到以下相似案例:\n"
            + "\n".join(examples_text)
            + f"\n\n"
            f"其中缺陷案例 {len(known_defective)} 个，正常案例 {len(known_normal)} 个。\n"
            f"\n"
            + (
                f"⚠️ 注意: 知识库中有 {len(known_defective)} 个相似缺陷案例，请高度警惕，仔细检查当前图像是否存在类似缺陷。\n\n"
                if len(known_defective) >= 2
                else ""
            )
            + f"请结合知识库参考案例，对当前图像重新判断。\n"
            f"回答格式与初步判断相同:\n"
            f"  YES [缺陷码] [HIGH|MED]: <一句描述>\n"
            f"  NO: <一句描述>"
        )

        prompt = apply_chat_template(
            self.processor, self.config, rag_prompt, num_images=1,
        )
        import tempfile as _tmp
        with _tmp.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            crop_image.convert("RGB").save(tmp_path, quality=92)
            result = generate(  # type: ignore[arg-type, call-arg]
                self.model, self.processor,  # type: ignore[arg-type]
                prompt,  # type: ignore[arg-type]
                image=tmp_path,
                max_tokens=max_tokens,
                verbose=False,
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        text = result.text if hasattr(result, "text") else str(result)
        return text.strip()


def scene_check_image(
    judge: GemmaDefectJudge,
    image: Image.Image,
    categories: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """
    Scene-level structural damage check — sends full image to Gemma.
    Catches catastrophic failures (pole snapped in two, full insulator string missing)
    that SAM may split into multiple 'normal-looking' individual instances.
    Returns list of alert dicts: {category, response, is_alert, defect_code, confidence}
    """
    alerts = []
    for category in categories:
        if category not in SCENE_CHECK_CATEGORIES:
            continue
        question = _build_scene_question(category)
        try:
            response = judge.judge(image, question, max_tokens=args.max_tokens)
        except Exception as e:
            print(f"  [SCENE] {category} check failed: {e}")
            continue
        is_alert, defect_code, confidence = judge.parse_response(response, category)
        alerts.append({
            "category": category,
            "response": response,
            "is_alert": is_alert,
            "defect_code": defect_code,
            "confidence": confidence,
        })
        if is_alert:
            print(f"  [SCENE ALERT] {category}: {defect_code}/{confidence} — {response[:80]}")
        else:
            print(f"  [SCENE] {category}: ok — {response[:60]}")
    return alerts


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

BBOX_LINE_WIDTH = 3


def _load_chinese_font(size: int) -> Any:
    candidates = [
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def draw_defect_results(
    image: Image.Image,
    all_records: list[dict[str, Any]],
) -> Image.Image:
    """Draw all component instances: green=normal, red=defective."""
    vis = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", vis.size, (0, 0, 0, 0))
    draw_vis = ImageDraw.Draw(vis)

    font = _load_chinese_font(16)

    # Draw in order: normal → peer-advisory → defective (defective on top)
    for draw_state in ("normal", "peer", "defective"):
        for rec in all_records:
            is_def = rec["is_defective"]
            is_peer = rec.get("peer_anomaly", False) and not is_def
            state = "defective" if is_def else ("peer" if is_peer else "normal")
            if state != draw_state:
                continue

            bbox = rec["bbox_xyxy"]
            mask = rec.get("mask")
            label = rec.get("label", rec["category"])

            if state == "defective":
                color = COLOR_DEFECT
                mask_alpha, lw, bg_alpha = 70, BBOX_LINE_WIDTH + 1, 210
            elif state == "peer":
                color = COLOR_PEER
                mask_alpha, lw, bg_alpha = 45, BBOX_LINE_WIDTH, 190
            else:
                color = COLOR_NORMAL
                mask_alpha, lw, bg_alpha = 25, BBOX_LINE_WIDTH - 1, 150

            if mask is not None:
                colored = Image.new("RGBA", vis.size, (*color, 0))
                colored.putalpha(Image.fromarray((mask.astype(np.uint8) * mask_alpha)))
                overlay = Image.alpha_composite(overlay, colored)

            if bbox is not None:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                draw_vis.rectangle([x1, y1, x2, y2], outline=color, width=max(1, lw))
                text_bbox = font.getbbox(label) if hasattr(font, "getbbox") else (0, 0, len(label) * 9, 16)
                tw = text_bbox[2] - text_bbox[0]
                th = text_bbox[3] - text_bbox[1]
                draw_vis.rectangle([x1, y1 - th - 6, x1 + tw + 8, y1], fill=(*color, bg_alpha))
                draw_vis.text((x1 + 4, y1 - th - 3), label, fill=(255, 255, 255), font=font)

    vis = Image.alpha_composite(vis, overlay).convert("RGB")

    # Draw scene-alert banner if any scene-level alerts exist
    scene_alerts_present = any(
        r.get("category", "").endswith("_scene") and r["is_defective"]
        for r in all_records
    )
    if scene_alerts_present:
        draw_final = ImageDraw.Draw(vis)
        banner_font = _load_chinese_font(20)
        banner_text = "⚠ 场景级结构损伤告警"
        draw_final.rectangle([0, 0, vis.width, 36], fill=(180, 0, 0))
        draw_final.text((8, 6), banner_text, fill=(255, 255, 255), font=banner_font)

    return vis


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

@dataclass
class DefectRecord:
    image_name: str
    category: str
    instance_idx: int
    bbox_xyxy: list[float] | None
    score: float | None
    gemma_response: str
    is_defective: bool
    mask: np.ndarray | None = field(default=None, repr=False)


def run_pipeline(args: argparse.Namespace) -> None:
    # --- Load SAM3 ---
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
            "project": str(Path(args.output_dir) / "ultralytics_tmp"),
            "name": "runs",
            "exist_ok": True,
        }
    )

    # --- Load Gemma-4 ---
    judge = GemmaDefectJudge(model_path=args.vlm_model)

    # --- Load RAG knowledge base (optional) ---
    kb = None
    if args.rag_kb:
        from defect_rag import DefectKnowledgeBase
        print(f"Loading RAG knowledge base from {args.rag_kb} ...")
        kb = DefectKnowledgeBase(args.rag_kb)
        kb_stats = kb.stats()
        total_kb = sum(v.get("normal", 0) + v.get("defective", 0) for v in kb_stats.values())
        print(f"  KB loaded: {total_kb} reviewed patches across all categories")

    # --- Setup output ---
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    crops_dir = output_dir / "crops"
    vis_dir.mkdir(exist_ok=True)
    if args.save_crops:
        crops_dir.mkdir(exist_ok=True)

    csv_path = output_dir / "defect_results.csv"
    csv_fields = [
        "image_name", "category", "instance_idx",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "sam_score", "is_defective", "defect_code", "confidence", "peer_anomaly",
        "rag_used", "initial_response", "gemma_response",
    ]

    # --- Collect images ---
    input_dir = Path(args.input_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp", ".JPG", ".JPEG", ".PNG"}
    images = sorted([p for p in input_dir.iterdir() if p.suffix in exts])
    if args.limit > 0:
        images = images[: args.limit]
    print(f"Found {len(images)} image(s) in {input_dir}")

    categories = args.categories

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()

        for img_idx, image_path in enumerate(images, start=1):
            print(f"\n[{img_idx}/{len(images)}] {image_path.name}")
            with Image.open(image_path) as img:
                image = img.convert("RGB")
            width, height = image.size

            all_records: list[dict[str, Any]] = []

            for category in categories:
                cfg = CATEGORY_CONFIG.get(category)
                if cfg is None:
                    print(f"  [WARN] unknown category: {category!r}, skipping")
                    continue

                component_prompts: list[str] = cfg["component_prompts"]
                question: str = cfg["defect_question"]
                comp_nms_iou = COMP_NMS_IOU.get(category, 0.50)

                # Short display name for bbox labels
                short_name = {
                    "insulator": "绝缘子",
                    "power_line": "导线",
                    "utility_pole": "电线杆",
                    "support_pole": "支撑杆",
                }.get(category, category)

                # Stage 1: SAM3 segment components
                predictor.set_image(str(image_path))
                results = predictor(text=component_prompts)
                raw_instances = extract_instances(results, component_prompts)

                if args.multiscale:
                    # Run at 1.5x scale and merge
                    large_sz = int(args.imgsz * 1.5)
                    try:
                        predictor.overrides["imgsz"] = large_sz
                        predictor.set_image(str(image_path))
                        results_large = predictor(text=component_prompts)
                        raw_large = extract_instances(results_large, component_prompts)
                        raw_instances = raw_instances + raw_large
                        print(f"  [{category}] multiscale: +{len(raw_large)} instances at {large_sz}px")
                    except Exception as _ms_err:
                        print(f"  [{category}] multiscale failed: {_ms_err}, using base scale only")
                    finally:
                        predictor.overrides["imgsz"] = args.imgsz
                        predictor.set_image(str(image_path))

                instances = dedupe_instances(raw_instances, comp_nms_iou)

                # Filter wire instances to remove non-wire detections (near-square blobs)
                if category == "power_line":
                    pre_filter = len(instances)
                    instances = [i for i in instances if is_valid_wire_instance(i)]
                    if len(instances) < pre_filter:
                        print(f"  [{category}] filtered {pre_filter - len(instances)} non-wire instance(s)")

                print(f"  [{category}] {len(instances)} component(s) after NMS (raw: {len(raw_instances)})")

                # Peer comparison: flag outliers relative to spatially nearest similar-size peers
                peer_flags = peer_anomaly_flags(instances)

                # Per-category crop padding: support_pole needs more context to see clamp
                cat_padding = 120 if category == "support_pole" else args.crop_padding

                defect_count = 0
                for inst_idx, inst in enumerate(instances, start=1):
                    if inst.bbox_xyxy is None:
                        continue

                    crop_box = clamp_crop_box(inst.bbox_xyxy, width, height, cat_padding)
                    if crop_box is None:
                        continue

                    crop_img = image.crop(crop_box)

                    # Optionally save crop
                    if args.save_crops:
                        crop_path = crops_dir / image_path.stem / f"{category}_{inst_idx:04d}.jpg"
                        crop_path.parent.mkdir(parents=True, exist_ok=True)
                        crop_img.convert("RGB").save(crop_path, quality=92)

                    # Stage 2: Gemma-4 VLM judgment
                    try:
                        response = judge.judge(crop_img, question, max_tokens=args.max_tokens)
                    except Exception as e:
                        print(f"    [ERROR] Gemma inference failed for {category} #{inst_idx}: {e}")
                        response = f"ERROR: {e}"

                    is_def, defect_code, confidence = judge.parse_response(response, category)
                    initial_response: str = response
                    rag_used: bool = False

                    # --- RAG second-pass ---
                    if kb is not None:
                        rag_results = kb.retrieve(crop_img, category, k=args.rag_k)
                        reviewed_count = sum(1 for r in rag_results if r["label"] in ("normal", "defective"))
                        if reviewed_count >= 1:
                            rag_used = True
                            try:
                                response = judge.judge_with_rag(
                                    crop_img, category, initial_response,
                                    rag_results, max_tokens=args.max_tokens,
                                )
                                rag_def, rag_code, rag_conf = judge.parse_response(response, category)
                                # YES-protection: initial defect verdict cannot be downgraded to NO by RAG
                                if is_def and not rag_def:
                                    print(f"    [RAG] YES-protection: keeping initial defect verdict ({defect_code}/{confidence})")
                                    response = initial_response
                                else:
                                    is_def, defect_code, confidence = rag_def, rag_code, rag_conf
                            except Exception as e:
                                print(f"    [RAG] second-pass failed: {e}, using initial verdict")
                                response = initial_response

                        # Auto-ingest HIGH-confidence results as pending for future KB growth
                        if args.rag_ingest and confidence == "HIGH":
                            try:
                                kb.add_patch(
                                    img=crop_img,
                                    category=category,
                                    label="pending",
                                    defect_code=defect_code,
                                    confidence=confidence,
                                    source_image=image_path.name,
                                    notes=f"auto-ingest from {image_path.name} inst#{inst_idx}",
                                    reviewed=False,
                                )
                            except Exception:
                                pass  # non-fatal

                    is_peer_anomaly = peer_flags[inst_idx - 1]
                    # Peer anomaly is advisory only: shown as orange "待核查" box,
                    # does NOT override Gemma's NO verdict.
                    rag_tag = " [RAG]" if rag_used else ""
                    verdict = f"DEFECT[{defect_code}/{confidence}]" if is_def else ("PEER?" if is_peer_anomaly else "ok")
                    peer_tag = " [peer]" if (is_peer_anomaly and not is_def) else ""
                    print(f"    #{inst_idx:03d} {verdict}{peer_tag}{rag_tag}: {response[:80]}")

                    # Write CSV row
                    bbox = inst.bbox_xyxy
                    writer.writerow({
                        "image_name": image_path.name,
                        "category": category,
                        "instance_idx": inst_idx,
                        "bbox_x1": round(bbox[0], 1) if bbox else "",
                        "bbox_y1": round(bbox[1], 1) if bbox else "",
                        "bbox_x2": round(bbox[2], 1) if bbox else "",
                        "bbox_y2": round(bbox[3], 1) if bbox else "",
                        "sam_score": round(inst.score, 4) if inst.score is not None else "",
                        "is_defective": is_def,
                        "defect_code": defect_code,
                        "confidence": confidence,
                        "peer_anomaly": is_peer_anomaly,
                        "rag_used": rag_used,
                        "initial_response": initial_response.replace("\n", " "),
                        "gemma_response": response.replace("\n", " "),
                    })

                    if is_def:
                        defect_count += 1

                    # Build bbox label: 设备-缺陷类型-置信度
                    # e.g. "绝缘子-裂缝-HIGH" or "导线 [正常]" or "[待核查] 导线"
                    if is_def:
                        # Map confidence to Chinese indicator
                        conf_zh = {"HIGH": "高", "MED": "中"}.get(confidence, confidence)
                        label = f"{short_name}-{defect_code}-{conf_zh}"
                    elif is_peer_anomaly:
                        label = f"[待核查] {short_name}"
                    else:
                        label = f"{short_name} [正常]"

                    all_records.append({
                        "category": category,
                        "bbox_xyxy": inst.bbox_xyxy,
                        "mask": inst.mask,
                        "label": label,
                        "is_defective": is_def,
                        "peer_anomaly": is_peer_anomaly,
                        "response": response,
                    })

                print(f"  [{category}] {defect_count}/{len(instances)} confirmed defective")

            # --- Scene-level structural check (方案三) ---
            if args.scene_check:
                scene_alerts = scene_check_image(judge, image, categories, args)
                for alert in scene_alerts:
                    if alert["is_alert"]:
                        # Add to CSV as scene-level row
                        writer.writerow({
                            "image_name": image_path.name,
                            "category": f"{alert['category']}_scene",
                            "instance_idx": -1,
                            "bbox_x1": "", "bbox_y1": "", "bbox_x2": "", "bbox_y2": "",
                            "sam_score": "",
                            "is_defective": True,
                            "defect_code": alert["defect_code"],
                            "confidence": alert["confidence"],
                            "peer_anomaly": False,
                            "rag_used": False,
                            "initial_response": "",
                            "gemma_response": alert["response"].replace("\n", " "),
                        })
                        # Add a scene-alert record for visualization (red border annotation)
                        all_records.append({
                            "category": f"{alert['category']}_scene",
                            "bbox_xyxy": None,
                            "mask": None,
                            "label": f"[场景告警] {alert['defect_code']}",
                            "is_defective": True,
                            "peer_anomaly": False,
                            "response": alert["response"],
                        })

            # Save visualization: green=normal, red=defective
            vis_img = draw_defect_results(image, all_records)
            vis_path = vis_dir / f"{image_path.stem}_result.jpg"
            vis_img.save(vis_path, quality=92)
            total_defects = sum(1 for r in all_records if r["is_defective"])
            total_instances = len(all_records)
            print(f"  => {total_defects}/{total_instances} defect(s) — saved: {vis_path.name}")

    print(f"\nDone. Results in {output_dir}")
    print(f"  CSV:   {csv_path}")
    print(f"  Vis:   {vis_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAM3 + Gemma-4 defect detection pipeline")
    p.add_argument("--model", default="SAM3/sam3.1_multiplex.pt", help="SAM3 model path")
    p.add_argument(
        "--vlm-model",
        default="mlx-community/gemma-4-e4b-it-4bit",
        help="MLX VLM model ID or local path",
    )
    p.add_argument("--input-dir", required=True, help="Directory of input images")
    p.add_argument("--output-dir", required=True, help="Output directory")
    p.add_argument(
        "--categories",
        nargs="+",
        default=["insulator", "power_line", "utility_pole", "support_pole"],
        choices=list(CATEGORY_CONFIG.keys()),
    )
    p.add_argument("--conf", type=float, default=0.30, help="SAM3 confidence threshold")
    p.add_argument("--imgsz", type=int, default=644, help="SAM3 inference image size")
    p.add_argument("--crop-padding", type=int, default=80, help="Padding around component bbox for crop")
    p.add_argument("--max-tokens", type=int, default=128, help="Max tokens for Gemma response")
    p.add_argument("--save-crops", action="store_true", help="Save component crops to disk")
    p.add_argument("--limit", type=int, default=0, help="Limit number of images (0 = all)")
    # RAG options
    p.add_argument("--rag-kb", default="", help="Path to RAG knowledge base directory (empty = disable RAG)")
    p.add_argument("--rag-k", type=int, default=4, help="Number of similar patches to retrieve per instance")
    p.add_argument("--rag-ingest", action="store_true", help="Auto-ingest HIGH-confidence detections into KB as pending")
    p.add_argument("--scene-check", action="store_true",
                   help="Run scene-level structural damage check on full image (方案三)")
    p.add_argument("--multiscale", action="store_true",
                   help="Run SAM at 1.5x scale too and merge results (catches small targets)")
    return p.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
