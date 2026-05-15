# SAM + Gemma Defect Detection Pipeline

Training-free pipeline for detecting defects in power infrastructure from drone imagery. Uses **SAM 3.1** for component segmentation and **Gemma 4** for defect classification, with optional **CLIP-based RAG** to improve accuracy on ambiguous cases.

## Architecture

```
                    ┌─────────────┐
   Drone image ───▶ │   SAM 3.1   │ ──▶ component masks + bboxes
                    └─────────────┘
                           │
                    ┌──────────────┐
                    │   Gemma 4    │ ──▶ YES/NO + defect type + confidence
                    │  (per crop)  │
                    └──────────────┘
                           │
                    ┌──────────────┐
                    │  RAG lookup  │ ──▶ retrieve similar known patches
                    │  (optional)  │     → second-pass prompt with examples
                    └──────────────┘
                           │
                    ┌──────────────┐
                    │  Final verdict│ ──▶ annotated image + CSV results
                    └──────────────┘
```

**Stage 1 — Segmentation:** SAM 3.1 segments infrastructure components using text prompts (e.g. "insulator", "power line"). Instances are deduplicated via NMS on mask IoU.

**Stage 2 — Classification:** Each component crop is sent to Gemma 4 with a category-specific inspection prompt. Gemma returns a binary judgment, defect type, and confidence level.

**Stage 3 — RAG (optional):** When enabled, a CLIP-embedded knowledge base retrieves visually similar known defects. A second Gemma pass uses these examples as context for a more accurate final verdict.

## Supported Components & Defects

| Category | Defect Types |
|---|---|
| **Insulator** | 裂缝 (crack), 缺角 (chipped), 闪络 (burn marks) |
| **Power Line** | 断股 (broken strand), 散股 (frayed strands) |
| **Utility Pole** | 裂缝 (crack), 破损 (spalling), 弯曲 (buckled) |
| **Support Pole** | 滑脱 (slipped rod), 松动 (loose/detached) |

## Setup

```bash
pip install -r requirements.txt
```

**Dependencies:** `ultralytics`, `numpy`, `Pillow`, `mlx-vlm`, `open-clip-torch`

**Model weights:** Place the SAM 3 checkpoint at `SAM3/sam3.1_multiplex.pt` (or pass `--sam-model` to point elsewhere). Gemma 4 is loaded from `mlx-community/gemma-4-e4b-it-4bit` via MLX by default.

## Usage

### Full pipeline (single image or directory)

```bash
python sam_gemma_pipeline.py --input ./images --output ./results --categories insulator power_line utility_pole support_pole
```

Options:
- `--rag` — enable RAG second-pass (requires built knowledge base)
- `--sam-model PATH` — path to SAM 3 checkpoint
- `--gemma-model PATH` — Gemma model ID or local path
- `--conf FLOAT` — SAM confidence threshold (default: varies by category)
- `--categories` — which component types to detect

### Batch defect detection (standalone)

```bash
python defect_batch_pipeline.py --input ./images --output ./batch_results
```

Runs the full two-stage pipeline across a directory of images with CSV output and optional visualization exports.

### Batch SAM 3.1 text segmentation

```bash
python batch_sam31_text_segment.py --input ./images --output ./segments --text insulator "power line"
```

Segmentation-only pass — useful for building the RAG knowledge base or for manual review workflows.

### Extract crops for knowledge base

```bash
# Extract component crops from a segmented dataset
python extract_crops.py extract --segmentation-dir ./segments --image-dir ./images --output ./crops

# Bulk-add labeled crops to the knowledge base
python extract_crops.py bulk-add ./crops/insulator/defective --cat insulator --label defective --code 裂缝
```

## RAG Knowledge Base

The knowledge base stores CLIP-embedded image patches labeled by category, condition (normal / defective / pending), and defect code. Gemma uses retrieved examples as few-shot context.

### Manage the knowledge base

```bash
# View statistics
python rag_manager.py stats

# Add a patch manually
python rag_manager.py add --cat insulator --label defective --code 裂缝 --path ./patch.jpg

# List patches
python rag_manager.py list --cat insulator --label defective

# Review pending patches (promote or reject)
python rag_manager.py review --cat insulator

# Promote high-confidence pending patches
python rag_manager.py promote-pending --cat insulator --auto

# Rebuild the CLIP index
python rag_manager.py rebuild

# Test retrieval
python rag_manager.py test-retrieve --cat insulator --path ./query.jpg
```

The knowledge base lives at `defect_kb/` by default. Override with `--kb-path`.

## Prepare Human Review Artifacts

```bash
python prepare_defect_review.py --segmentation-dir ./segments --output ./review
```

Generates contact sheets, per-category crop folders, and a CSV manifest sorted by review priority — designed for human-in-the-loop workflows.

## Prompt Optimization

```bash
python prompt_optimizer.py --category insulator --defect 裂缝 --image ./test.jpg
```

Builds and evaluates prompt ensembles for a given category/defect combination. Supports tiled inference for large images.

## Output Format

Each pipeline run produces:
- **`defect_results.csv`** — per-instance records with image name, category, defect code, confidence, bbox, and source prompt
- **Visualizations** — annotated images with color-coded bboxes (green = normal, red = defective, orange = peer advisory)
- **Component crops** — individual crops per detected instance

## Project Structure

```
sam_gemma_pipeline.py        Main two-stage pipeline (SAM → Gemma → RAG → verdict)
defect_batch_pipeline.py     Batch processing variant
defect_detection_config.py   Defect type definitions and per-category configuration
defect_rag.py                CLIP-embedded RAG knowledge base
rag_manager.py               CLI for knowledge base management
extract_crops.py             Crop extraction and bulk KB population
batch_sam31_text_segment.py  Batch SAM 3.1 text-prompt segmentation
prepare_defect_review.py     Human review artifact generator
prompt_optimizer.py          Prompt ensemble builder and evaluator
run_sam3_seg.py              SAM 3 segmentation smoke test
```
