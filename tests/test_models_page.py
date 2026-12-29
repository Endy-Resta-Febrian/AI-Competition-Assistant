"""docs/MODELS.md lists every model that the code or the configuration names."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "MODELS.md"
# Files that name the pretrained models they load, as "owner/model".
SOURCES = ("src/pretrained/models.py", "src/vision/fold_finetune.py", "src/vision/panoptic_finetune.py",
           "src/vision/zero_shot_pairs.py", "src/notebook/zero_shot_images.py", "src/exam_cheating/clip.py")
OWNERS = "BiliSakura|LazarusNLP|facebook|google|indobenchmark|indolem|nvidia|openai|openmmlab"


class ModelsPageTest(unittest.TestCase):
    def setUp(self):
        self.page = PAGE.read_text(encoding="utf-8")

    def test_pretrained_models_are_listed(self):
        for source in SOURCES:
            names = re.findall(rf'"((?:{OWNERS})/[\w.-]+)"', (ROOT / source).read_text(encoding="utf-8"))
            self.assertTrue(names, source)
            for name in names:
                self.assertIn(f"https://huggingface.co/{name})", self.page, source)

    def test_registered_models_are_listed(self):
        from src.pretrained.models import MODELS, TEXT_MODELS
        for model in [*MODELS.values(), *TEXT_MODELS.values()]:
            self.assertIn(f"https://huggingface.co/{model.repo})", self.page)

    def test_assistant_models_are_listed(self):
        config = json.loads((ROOT / "config" / "models.json").read_text(encoding="utf-8-sig"))
        for profile, settings in config["profiles"].items():
            self.assertIn(f"| `{profile}` |", self.page)
            self.assertIn(f"`{settings['model']}`", self.page)

    def test_links_to_files_exist(self):
        for target in re.findall(r"\]\((?!https?://)([^)#]+)", self.page):
            self.assertTrue((PAGE.parent / target).exists(), target)


if __name__ == "__main__":
    unittest.main()
