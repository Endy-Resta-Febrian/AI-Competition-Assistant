"""Command line: python -m src.notebook images"""
import argparse
import sys
from pathlib import Path

from src.notebook import zero_shot_images as z


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.notebook")
    c = p.add_subparsers(dest="kind", required=True).add_parser(
        "images", help="notebook that classifies pictures without labelled data")
    c.add_argument("--images", required=True, help="folder with the pictures, or with one folder per pair")
    c.add_argument("--context", help="task description (.md or .txt); the local model reads the classes from it")
    c.add_argument("--classes", help="class names, separated by commas")
    c.add_argument("--descriptions", help="use the sentences of this file instead of the local model")
    c.add_argument("--title", default="Klasifikasi citra tanpa label")
    c.add_argument("--output", required=True, help="new .ipynb file")
    a = p.parse_args(argv)
    try:
        if not a.context and not a.descriptions:
            raise ValueError("Give --context (the local model writes the descriptions) or --descriptions.")
        if Path(a.output).suffix.lower() != ".ipynb" or Path(a.output).exists():
            raise ValueError(f"--output must be a new .ipynb file: {a.output}")
        if not Path(a.images).is_dir():
            raise ValueError(f"Folder not found: {a.images}")
        info = z.inspect_folder(a.images)
        if info is None:
            raise ValueError(f"No pictures in {a.images}")
        context = Path(a.context).read_text(encoding="utf-8-sig") if a.context else ""
        ask, name = (None, "") if a.descriptions else z.local_model()
        info = z.describe(info, context, [v.strip() for v in a.classes.split(",") if v.strip()] if a.classes else None,
                          z.read_prompts(a.descriptions) if a.descriptions else None, ask, f"AI lokal {name}")
        z.write(z.build(info, a.title), a.output)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    for label, lines in info["prompts"].items():
        print(label, *lines, sep="\n    ")
    if info["simple"]:
        print("WARNING: the model gave nothing usable for", info["simple"], "- edit PROMPTS in the notebook")
    print(f"Notebook: {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
