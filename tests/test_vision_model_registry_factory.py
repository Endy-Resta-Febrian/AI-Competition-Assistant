import unittest

import torch

from src.vision.model_registry import (
    DEFAULT_MODEL_SPECS,
    VisionModelRegistry,
    VisionModelSpec,
)
from src.vision.model_factory import VisionModelFactory


class TestVisionModelRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = VisionModelRegistry()

    def test_default_registry_contains_five_smoke_tested_models(self):
        self.assertEqual(len(self.registry), 5)

    def test_all_model_ids_are_unique(self):
        ids = [spec.model_id for spec in self.registry.list_models()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_classification_filter(self):
        models = self.registry.list_models("classification")
        self.assertEqual(
            {spec.model_id for spec in models},
            {"mobilenet_v3_small", "resnet18"},
        )

    def test_detection_filter(self):
        models = self.registry.for_task("detection")
        self.assertEqual(len(models), 1)
        self.assertEqual(
            models[0].model_id,
            "fasterrcnn_mobilenet_v3_large_320_fpn",
        )

    def test_segmentation_filter(self):
        models = self.registry.list_models("segmentation")
        self.assertEqual(len(models), 2)

    def test_unknown_model_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.registry.get("unknown_model")

    def test_invalid_task_filter_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.registry.list_models("image_generation")

    def test_duplicate_registration_is_rejected(self):
        with self.assertRaises(ValueError):
            self.registry.register(DEFAULT_MODEL_SPECS[0])

    def test_invalid_input_size_is_rejected(self):
        spec = VisionModelSpec(
            model_id="invalid_size_model",
            display_name="Invalid",
            task_type="classification",
            architecture="invalid",
            framework="pytorch",
            input_size=(0, 224),
            compatible_annotation_formats=(),
            output_contract="tensor",
        )
        with self.assertRaises(ValueError):
            self.registry.register(spec)

    def test_pretrained_capability_cannot_be_registered(self):
        spec = VisionModelSpec(
            model_id="pretrained_model",
            display_name="Pretrained",
            task_type="classification",
            architecture="pretrained",
            framework="pytorch",
            input_size=(224, 224),
            compatible_annotation_formats=(),
            output_contract="tensor",
            supports_pretrained=True,
        )
        with self.assertRaises(ValueError):
            self.registry.register(spec)


class TestVisionModelFactory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.factory = VisionModelFactory()

    def test_factory_uses_default_registry(self):
        self.assertEqual(len(self.factory.registry), 5)

    def test_mobile_net_factory_and_forward(self):
        model = self.factory.create(
            "mobilenet_v3_small",
            num_classes=3,
            device="cpu",
        )
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 3))

    def test_resnet_factory_and_forward(self):
        model = self.factory.create(
            "resnet18",
            num_classes=4,
            device="cpu",
        )
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 4))

    def test_tiny_unet_factory_and_forward(self):
        model = self.factory.create(
            "tiny_unet",
            num_classes=3,
            device="cpu",
        )
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(output.shape), (1, 3, 64, 64))

    def test_deeplab_factory_and_forward(self):
        model = self.factory.create(
            "deeplabv3_mobilenet_v3_large",
            num_classes=3,
            device="cpu",
        )
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(1, 3, 64, 64))
        self.assertIn("out", output)
        self.assertEqual(tuple(output["out"].shape), (1, 3, 64, 64))

    def test_detection_factory_class_count_includes_background(self):
        model = self.factory.create(
            "fasterrcnn_mobilenet_v3_large_320_fpn",
            num_classes=3,
            device="cpu",
        )
        self.assertEqual(model.roi_heads.box_predictor.cls_score.out_features, 3)

    def test_pretrained_true_is_rejected(self):
        with self.assertRaises(ValueError):
            self.factory.create(
                "resnet18",
                num_classes=3,
                pretrained=True,
            )

    def test_invalid_class_count_is_rejected(self):
        with self.assertRaises(ValueError):
            self.factory.create("resnet18", num_classes=1)

    def test_non_integer_class_count_is_rejected(self):
        with self.assertRaises(TypeError):
            self.factory.create("resnet18", num_classes=2.5)

    def test_invalid_device_is_rejected(self):
        with self.assertRaises(ValueError):
            self.factory.create(
                "resnet18",
                num_classes=3,
                device="not-a-device",
            )

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(KeyError):
            self.factory.create("unknown_model", num_classes=3)

    def test_auto_device_creates_a_model(self):
        model = self.factory.create(
            "tiny_unet",
            num_classes=3,
            device="auto",
        )
        self.assertIsNotNone(next(model.parameters()))


if __name__ == "__main__":
    unittest.main()
