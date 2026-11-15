import unittest

from src.competition.task_registry import TaskRegistry
from src.competition.adapters.regression import RegressionTaskAdapter
from src.competition.adapters.classification import (
    ClassificationTaskAdapter,
)


class TestTaskRegistry(unittest.TestCase):

    def setUp(self):
        self.registry = TaskRegistry()

    def test_registers_default_regression_adapter(self):
        adapter = self.registry.resolve("regression")
        self.assertIsInstance(adapter, RegressionTaskAdapter)

    def test_registers_default_classification_adapter(self):
        adapter = self.registry.resolve("classification")
        self.assertIsInstance(adapter, ClassificationTaskAdapter)

    def test_default_task_list(self):
        self.assertEqual(
            self.registry.list_tasks(),
            ["classification", "regression"],
        )

    def test_normalizes_task_type(self):
        adapter = self.registry.resolve(" Regression ")
        self.assertIsInstance(adapter, RegressionTaskAdapter)

    def test_supports_registered_task(self):
        self.assertTrue(self.registry.supports("regression"))
        self.assertTrue(self.registry.supports("classification"))

    def test_unknown_task_is_not_supported(self):
        self.assertFalse(self.registry.supports("segmentation"))

        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.registry.resolve("segmentation")

    def test_rejects_empty_task_type(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.registry.resolve(" ")

    def test_rejects_non_adapter(self):
        with self.assertRaisesRegex(TypeError, "CompetitionTaskAdapter"):
            self.registry.register(object())

    def test_rejects_duplicate_task_registration(self):
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.registry.register(RegressionTaskAdapter())

    def test_allows_explicit_overwrite(self):
        replacement = RegressionTaskAdapter(random_state=99)

        registered = self.registry.register(
            replacement,
            overwrite=True,
        )

        self.assertIs(registered, replacement)
        self.assertIs(
            self.registry.resolve("regression"),
            replacement,
        )

    def test_rejects_non_boolean_overwrite(self):
        with self.assertRaisesRegex(TypeError, "boolean"):
            self.registry.register(
                RegressionTaskAdapter(),
                overwrite="yes",
            )

    def test_custom_registry_without_defaults(self):
        registry = TaskRegistry(include_defaults=False)

        self.assertEqual(registry.list_tasks(), [])

        registry.register(RegressionTaskAdapter())

        self.assertEqual(registry.list_tasks(), ["regression"])

    def test_rejects_invalid_adapter_iterable(self):
        with self.assertRaisesRegex(TypeError, "iterable"):
            TaskRegistry(adapters="regression")


if __name__ == "__main__":
    unittest.main()
