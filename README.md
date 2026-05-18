# SAM3 + Gemma Defect Detection Pipeline

Training-free defect detection pipeline for power-infrastructure inspection images.
The main entrypoint is `sam_gemma_pipeline.py`, which combines:

1. **SAM3 open-vocabulary segmentation** for device extraction
2. **Gemma-4 VLM inspection** for per-device defect judgment
3. **Optional visual RAG review** against a curated knowledge base
4. **Annotated outputs + CSV records** for review and audit

This repository is built around drone / field inspection images of four device categories:

- `insulator`
- `power_line`
- `utility_pole`
- `support_pole`

## What the pipeline does

For each image in an input directory, the pipeline:

1. Uses SAM3 text prompts to locate infrastructure components
2. Deduplicates overlapping masks / boxes
3. Crops each component with padding for context
4. Asks Gemma whether the crop contains a real defect
5. Optionally retrieves similar reviewed examples from the knowledge base
6. Produces:
   - `defect_results.csv`
   - annotated result images
   - optional component crops

## Current detection logic

### Component categories and defect codes

| Category | Meaning | Defect codes used by the pipeline |
| --- | --- | --- |
| `insulator` | 绝缘子 | `裂缝`, `缺角`, `闪络` |
| `power_line` | 导线 | `断股`, `散股` |
| `utility_pole` | 电线杆 | `裂缝`, `破损`, `弯曲` |
| `support_pole` | 支撑杆 / 拉线支撑构件 | `滑脱`, `松动` |

### Main engineering behavior already implemented

The primary pipeline in `sam_gemma_pipeline.py` currently includes:

- broader SAM prompt sets per category
- per-category NMS deduplication
- larger default crop padding (`--crop-padding 80`)
- optional multiscale SAM pass (`--multiscale`)
- optional scene-level catastrophic check (`--scene-check`)
- optional RAG second-pass review (`--rag-kb`)
- RAG YES-protection so a first-pass positive is not downgraded to NO by the review pass
- optional pending-patch auto-ingest (`--rag-ingest`)

## Repository layout

```text
sam_gemma_pipeline.py      Main production pipeline
extract_crops.py           Extract crops for manual KB curation; bulk-add sorted crops
rag_manager.py             CLI for KB stats / review / rebuild / retrieval testing
defect_rag.py              CLIP embedding + KB storage + retrieval engine
requirements.txt           Python dependencies
SAM3/                      Expected default location of SAM3 checkpoint
results/                   Example output folders from local runs
defect_kb/                 Default visual knowledge base directory
```

## Deployment / environment setup

This project is currently designed for **local deployment on macOS with Apple Silicon** because the VLM path uses `mlx-vlm`.

### 1. Clone the repository

```bash
git clone git@github.com:0zheermao0/sam-defect-pipeline.git
cd sam-defect-pipeline
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

If Gemma loading fails with errors like `KeyError: 'gemma4'` or “Transformers does not recognize this architecture”, upgrade the VLM-related packages:

```bash
pip install --upgrade transformers mlx-vlm
```

### 4. Place the SAM3 model checkpoint

The default CLI expects:

```text
SAM3/sam3.1_multiplex.pt
```

If your checkpoint is stored elsewhere, pass it explicitly with `--model`.

### 5. Verify the installation

```bash
python3 sam_gemma_pipeline.py --help
python3 extract_crops.py --help
python3 rag_manager.py --help
```

If these commands print help successfully, the basic environment is ready.

## Quick start

### Run the full pipeline on an image directory

```bash
python3 sam_gemma_pipeline.py \
  --input-dir /path/to/images \
  --output-dir results/run_001 \
  --rag-kb defect_kb \
  --rag-k 4 \
  --scene-check \
  --multiscale \
  --save-crops
```

### Minimal run without RAG

```bash
python3 sam_gemma_pipeline.py \
  --input-dir /path/to/images \
  --output-dir results/run_no_rag
```

## Main CLI reference

`sam_gemma_pipeline.py` is the main entrypoint.

### Required arguments

- `--input-dir` — directory containing input images
- `--output-dir` — output directory for CSV and visualizations

### Optional arguments

- `--model` — SAM3 model path, default: `SAM3/sam3.1_multiplex.pt`
- `--vlm-model` — MLX VLM model ID or local path, default: `mlx-community/gemma-4-e4b-it-4bit`
- `--categories` — subset of categories to run
- `--conf` — SAM confidence threshold, default: `0.30`
- `--imgsz` — SAM inference size, default: `644`
- `--crop-padding` — context padding around each crop, default: `80`
- `--max-tokens` — max tokens for Gemma response, default: `128`
- `--save-crops` — save extracted per-instance crops
- `--limit` — process only the first N images
- `--rag-kb` — path to KB root; empty disables RAG
- `--rag-k` — number of retrieved neighbors per crop, default: `4`
- `--rag-ingest` — auto-ingest high-confidence detections into KB as `pending`
- `--scene-check` — add scene-level catastrophic checks
- `--multiscale` — rerun SAM at 1.5x scale and merge detections

### Example: target only insulators and power lines

```bash
python3 sam_gemma_pipeline.py \
  --input-dir /path/to/images \
  --output-dir results/wires_and_insulators \
  --categories insulator power_line \
  --rag-kb defect_kb \
  --multiscale
```

## Output structure

A typical run creates:

```text
results/run_001/
├── defect_results.csv
├── visualizations/
│   ├── xxx_result.jpg
│   └── ...
└── crops/                  # only when --save-crops is enabled
    ├── image_a/
    │   ├── insulator_0001.jpg
    │   └── ...
    └── ...
```

### `defect_results.csv`

The CSV contains one row per component instance, including:

- `image_name`
- `category`
- `instance_idx`
- bounding box coordinates
- `sam_score`
- `is_defective`
- `defect_code`
- `confidence`
- `peer_anomaly`
- `rag_used`
- `initial_response`
- `gemma_response`

This makes the run auditable even when the natural-language explanation needs manual review.

### Visualization semantics

Annotated images use these conventions:

- **green** — judged normal
- **red** — judged defective
- **orange** — peer anomaly / `待核查` advisory
- **scene alert label** — image-level catastrophic alert added by `--scene-check`

## Visual knowledge base (RAG)

The knowledge base stores reviewed image patches by category and label.

### KB labels

- `normal`
- `defective`
- `pending`

### Default KB root

```text
defect_kb/
```

### KB structure

```text
defect_kb/
├── metadata.json
├── index/
├── insulator/
│   ├── normal/
│   ├── defective/
│   └── pending/
├── power_line/
├── utility_pole/
└── support_pole/
```

### How retrieval works

`defect_rag.py`:

- embeds each patch with CLIP
- stores metadata on disk
- builds per-category embedding matrices
- retrieves top-K visually similar reviewed patches by cosine similarity

The pipeline then uses those matches in a second Gemma pass for more conservative review.

## Recommended knowledge-base workflow

This is the intended workflow for improving accuracy over time.

### Step 1: extract all component crops for manual sorting

```bash
python3 extract_crops.py \
  --input-dir /path/to/raw_images \
  --output-dir crops_for_review \
  --categories insulator power_line utility_pole support_pole
```

Optional arguments:

- `--model`
- `--conf`
- `--imgsz`
- `--crop-padding`
- `--limit`

This produces a folder like:

```text
crops_for_review/
├── insulator/
├── power_line/
├── utility_pole/
├── support_pole/
└── manifest.csv
```

### Step 2: manually sort crops

Create subfolders such as:

```text
crops_for_review/insulator/normal/
crops_for_review/insulator/defective/
crops_for_review/power_line/defective/
```

Move reviewed crops into the correct folders.

### Step 3: bulk-add reviewed crops into the KB

Example: add confirmed normal insulators

```bash
python3 extract_crops.py \
  --bulk-add crops_for_review/insulator/normal \
  --cat insulator \
  --label normal \
  --kb defect_kb
```

Example: add cracked insulators

```bash
python3 extract_crops.py \
  --bulk-add crops_for_review/insulator/defective \
  --cat insulator \
  --label defective \
  --code 裂缝 \
  --conf-level HIGH \
  --kb defect_kb
```

Example: add broken wire crops

```bash
python3 extract_crops.py \
  --bulk-add crops_for_review/power_line/defective \
  --cat power_line \
  --label defective \
  --code 断股 \
  --conf-level HIGH \
  --kb defect_kb
```

### Step 4: inspect the KB

```bash
python3 rag_manager.py --kb defect_kb stats
python3 rag_manager.py --kb defect_kb list --cat insulator --label defective
python3 rag_manager.py --kb defect_kb test-retrieve /path/to/query.jpg --cat insulator --k 4
```

### Step 5: run the pipeline with RAG enabled

```bash
python3 sam_gemma_pipeline.py \
  --input-dir /path/to/images \
  --output-dir results/with_rag \
  --rag-kb defect_kb \
  --rag-k 4 \
  --scene-check \
  --multiscale
```

## `rag_manager.py` reference

The KB manager supports these subcommands:

- `stats` — show patch counts per category / label
- `list` — list patches and metadata
- `add` — manually add a patch from an image file
- `review` — update label / defect code / notes for an existing patch
- `delete` — remove a patch from the KB
- `promote-pending` — inspect or auto-promote pending patches
- `rebuild` — rebuild indexes
- `test-retrieve` — retrieve nearest neighbors for an image

### Example commands

```bash
python3 rag_manager.py --kb defect_kb stats
python3 rag_manager.py --kb defect_kb add /path/to/crop.jpg --cat insulator --label defective --code 裂缝 --conf HIGH
python3 rag_manager.py --kb defect_kb review abc123 --label normal --notes "false positive"
python3 rag_manager.py --kb defect_kb promote-pending --cat power_line --auto
python3 rag_manager.py --kb defect_kb rebuild
python3 rag_manager.py --kb defect_kb test-retrieve /path/to/query.jpg --cat power_line --k 4
```

## Suggested operating modes

### Fast baseline run

Use this when you want a quick first pass:

```bash
python3 sam_gemma_pipeline.py \
  --input-dir /path/to/images \
  --output-dir results/baseline
```

### Higher-recall run

Use this when the main concern is missed detections:

```bash
python3 sam_gemma_pipeline.py \
  --input-dir /path/to/images \
  --output-dir results/high_recall \
  --multiscale \
  --scene-check \
  --rag-kb defect_kb \
  --rag-k 4
```

### Audit / review run

Use this when you want crops, CSV, and future KB growth together:

```bash
python3 sam_gemma_pipeline.py \
  --input-dir /path/to/images \
  --output-dir results/audit \
  --rag-kb defect_kb \
  --rag-k 4 \
  --rag-ingest \
  --scene-check \
  --multiscale \
  --save-crops
```

## Deployment notes for another machine

If you want to deploy this project onto another Mac workstation:

1. clone the repo
2. create a fresh venv
3. install `requirements.txt`
4. run `pip install --upgrade transformers mlx-vlm`
5. copy or download the SAM checkpoint to `SAM3/sam3.1_multiplex.pt`
6. copy the curated `defect_kb/` directory if you want RAG immediately available
7. run `python3 sam_gemma_pipeline.py --help` as a smoke test
8. run a small dataset with `--limit 1` before processing a full folder

If you deploy without copying `defect_kb/`, the pipeline still works, but only in non-RAG mode unless you provide a populated KB path.

## Troubleshooting

### 1. Gemma model architecture is not recognized

Symptoms:

- `KeyError: 'gemma4'`
- “Transformers does not recognize this architecture”

Fix:

```bash
pip install --upgrade transformers mlx-vlm
```

### 2. Some devices are not detected at all

Try:

- enabling `--multiscale`
- increasing `--imgsz`
- lowering `--conf` slightly
- running fewer categories at once for debugging
- checking whether the object is too small or too blurred in the source image

### 3. The crop contains too little context for Gemma

Increase crop padding:

```bash
python3 sam_gemma_pipeline.py \
  --input-dir /path/to/images \
  --output-dir results/padded \
  --crop-padding 120
```

### 4. RAG responses look truncated

If the model response is too short or ends early, try increasing:

```bash
--max-tokens 192
```

or

```bash
--max-tokens 256
```

### 5. Large batches stop unexpectedly on heavy images

Try:

- running a smaller subset with `--limit`
- splitting the dataset into smaller folders
- disabling `--multiscale` for the first pass
- checking very dense images with many raw detections separately

### 6. RAG is not helping enough

Check the KB quality first:

```bash
python3 rag_manager.py --kb defect_kb stats
python3 rag_manager.py --kb defect_kb test-retrieve /path/to/query.jpg --cat insulator --k 4
```

If retrieval examples are weak, add more reviewed normal and defective crops for that category.

## Notes on audit and review

For borderline cases, review both:

- `initial_response`
- `gemma_response`

in `defect_results.csv`.

That is the easiest way to inspect when the first-pass VLM answer and the RAG-reviewed answer differ.

## Related scripts

This repository also contains older or auxiliary utilities such as:

- `defect_batch_pipeline.py`
- `batch_sam31_text_segment.py`
- `prepare_defect_review.py`
- `prompt_optimizer.py`
- `run_sam3_seg.py`

They can still be useful for experiments, but `sam_gemma_pipeline.py` is the primary pipeline documented here.
