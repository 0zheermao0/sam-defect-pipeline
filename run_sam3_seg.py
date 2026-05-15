from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an Ultralytics SAM3 segmentation smoke test.")
    parser.add_argument("--model", default="sam3.pt", help="Path to SAM3/SAM3.1 checkpoint, e.g. sam3.pt")
    parser.add_argument("--image", default="test.jpg", help="Path to input image")
    parser.add_argument("--mode", choices=("point", "text"), default="point", help="Segmentation prompt mode")
    parser.add_argument("--text", nargs="+", default=["object"], help="Text prompts for text mode")
    parser.add_argument("--x", type=int, default=320, help="Positive point x coordinate for point mode")
    parser.add_argument("--y", type=int, default=240, help="Positive point y coordinate for point mode")
    return parser.parse_args()


def require_file(path: str, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def run_point_mode(model_path: Path, image_path: Path, x: int, y: int) -> None:
    from ultralytics import SAM

    model = SAM(str(model_path))
    results = model.predict(
        source=str(image_path),
        points=[[x, y]],
        labels=[1],
        save=True,
    )
    print(f"point mode completed: {len(results)} result(s)")


def run_text_mode(model_path: Path, image_path: Path, text: list[str]) -> None:
    from ultralytics.models.sam import SAM3SemanticPredictor

    predictor = SAM3SemanticPredictor(
        overrides={
            "conf": 0.25,
            "task": "segment",
            "mode": "predict",
            "model": str(model_path),
            "half": False,
            "save": True,
        }
    )
    predictor.set_image(str(image_path))
    results = predictor(text=text)
    print(f"text mode completed: {len(results)} result(s)")


def main() -> None:
    args = parse_args()
    model_path = require_file(args.model, "model checkpoint")
    image_path = require_file(args.image, "input image")

    if args.mode == "point":
        run_point_mode(model_path, image_path, args.x, args.y)
    else:
        run_text_mode(model_path, image_path, args.text)


if __name__ == "__main__":
    main()
