import argparse
import json
from pathlib import Path

from .model import ClassyImg, load_image


def main():
    parser = argparse.ArgumentParser(description="Rank candidate labels for an image with ClassyImg.")
    parser.add_argument("image", type=Path)
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parents[1] / "weights" / "classyimg.json")
    parser.add_argument("--base", action="store_true", help="Run the pretrained SigLIP 2 baseline")
    parser.add_argument("--document", action="store_true", help="Use Granite Docling text evidence")
    parser.add_argument("--device", help="Torch device, e.g. cpu, mps or cuda")
    args = parser.parse_args()
    if not args.base and not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint {args.checkpoint}. Train ClassyImg or select --base.")
    model = ClassyImg(None if args.base else args.checkpoint, args.device)
    print(json.dumps(model.classify(load_image(args.image), args.labels, args.document), indent=2))


if __name__ == "__main__":
    main()
