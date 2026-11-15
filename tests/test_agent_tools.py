import tempfile

import unittest

from pathlib import Path

from unittest.mock import patch



from src.agent.tools import (

    ToolDefinition,

    ToolRegistry,

    create_default_tool_registry,

)





class TestToolRegistry(unittest.TestCase):



    def setUp(self):

        self.registry = ToolRegistry()



    def make_definition(self, name="example_tool", handler=None):

        return ToolDefinition(

            name=name,

            description="A test tool.",

            parameters={

                "type": "object",

                "properties": {

                    "value": {"type": "string"},

                },

                "required": ["value"],

                "additionalProperties": False,

            },

            handler=handler or (

                lambda value: {"value": value}

            ),

        )



    def test_register_and_execute(self):

        self.registry.register(self.make_definition())



        result = self.registry.execute(

            "example_tool",

            {"value": "hello"},

        )



        self.assertEqual(result, {"value": "hello"})



    def test_rejects_duplicate(self):

        definition = self.make_definition()

        self.registry.register(definition)



        with self.assertRaises(ValueError):

            self.registry.register(definition)



    def test_rejects_unknown_tool(self):

        with self.assertRaises(KeyError):

            self.registry.execute("missing_tool", {})



    def test_rejects_non_object_arguments(self):

        self.registry.register(self.make_definition())



        with self.assertRaises(TypeError):

            self.registry.execute("example_tool", "hello")



    def test_rejects_missing_required_argument(self):

        self.registry.register(self.make_definition())



        with self.assertRaises(ValueError):

            self.registry.execute("example_tool", {})



    def test_rejects_unexpected_argument(self):

        self.registry.register(self.make_definition())



        with self.assertRaises(ValueError):

            self.registry.execute(

                "example_tool",

                {

                    "value": "hello",

                    "extra": "not allowed",

                },

            )



    def test_rejects_wrong_argument_type(self):

        self.registry.register(self.make_definition())



        with self.assertRaises(TypeError):

            self.registry.execute(

                "example_tool",

                {"value": 123},

            )



    def test_model_schema_format(self):

        self.registry.register(self.make_definition())



        schemas = self.registry.model_schemas()



        self.assertEqual(len(schemas), 1)

        self.assertEqual(schemas[0]["type"], "function")

        self.assertEqual(

            schemas[0]["function"]["name"],

            "example_tool",

        )



    def test_mutating_tool_requires_confirmation(self):

        definition = ToolDefinition(

            name="mutating_tool",

            description="A mutation test.",

            parameters={

                "type": "object",

                "properties": {},

                "required": [],

                "additionalProperties": False,

            },

            handler=lambda: "changed",

            read_only=False,

            requires_confirmation=True,

        )



        self.registry.register(definition)



        with self.assertRaises(PermissionError):

            self.registry.execute("mutating_tool", {})



        result = self.registry.execute(

            "mutating_tool",

            {},

            confirmed=True,

        )



        self.assertEqual(result, "changed")



    def test_rejects_confirmation_on_read_only_tool(self):

        definition = ToolDefinition(

            name="invalid_tool",

            description="Invalid policy.",

            parameters={

                "type": "object",

                "properties": {},

            },

            handler=lambda: None,

            read_only=True,

            requires_confirmation=True,

        )



        with self.assertRaises(ValueError):

            self.registry.register(definition)



    def test_rejects_invalid_name(self):

        with self.assertRaises(ValueError):

            self.registry.register(

                self.make_definition(name="Bad Tool")

            )



    def test_rejects_non_callable_handler(self):

        definition = self.make_definition(

            handler="not callable"

        )



        with self.assertRaises(TypeError):

            self.registry.register(definition)





class TestDefaultReadOnlyTools(unittest.TestCase):



    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.root = Path(self.temp.name)



        self.registry = create_default_tool_registry(

            allowed_roots=[self.root]

        )



    def tearDown(self):

        self.temp.cleanup()



    def test_registers_three_read_only_tools(self):

        self.assertEqual(

            set(self.registry.names),

            {

                "inspect_csv",

                "inspect_directory",

                "get_project_status",

            },

        )



        self.assertTrue(

            all(

                item["read_only"]

                for item in self.registry.describe()

            )

        )



    def test_inspect_csv(self):

        csv_path = self.root / "sample.csv"



        csv_path.write_text(

            "name,value\nalpha,1\nbeta,2\n",

            encoding="utf-8",

        )



        result = self.registry.execute(

            "inspect_csv",

            {"path": str(csv_path)},

        )



        self.assertEqual(result["rows"], 2)

        self.assertEqual(result["columns"], 2)

        self.assertEqual(

            result["column_names"],

            ["name", "value"],

        )



    def test_inspect_csv_rejects_directory(self):
        directory = self.root / "not_a_csv_file"
        directory.mkdir()

        with self.assertRaises(IsADirectoryError):
            self.registry.execute(
                "inspect_csv",
                {"path": str(directory)},
            )


    def test_inspect_csv_rejects_external_path(self):

        with tempfile.TemporaryDirectory() as outside:

            csv_path = Path(outside) / "private.csv"

            csv_path.write_text(

                "secret\nvalue\n",

                encoding="utf-8",

            )



            with self.assertRaises(PermissionError):

                self.registry.execute(

                    "inspect_csv",

                    {"path": str(csv_path)},

                )



    def test_inspect_directory_counts_immediate_files_only(self):

        data_dir = self.root / "data"

        nested = data_dir / "nested"

        nested.mkdir(parents=True)



        (data_dir / "one.csv").write_text(

            "a\n1\n",

            encoding="utf-8",

        )



        (data_dir / "two.png").write_bytes(b"image")



        (nested / "hidden.csv").write_text(

            "x\n1\n",

            encoding="utf-8",

        )



        result = self.registry.execute(

            "inspect_directory",

            {"path": str(data_dir)},

        )



        self.assertEqual(result["total_supported_files"], 2)

        self.assertEqual(

            result["files_by_extension"][".csv"],

            1,

        )

        self.assertEqual(

            result["files_by_extension"][".png"],

            1,

        )



    def test_inspect_directory_rejects_external_path(self):

        with tempfile.TemporaryDirectory() as outside:

            with self.assertRaises(PermissionError):

                self.registry.execute(

                    "inspect_directory",

                    {"path": outside},

                )



    def test_inspect_csv_rejects_path_traversal(self):

        with tempfile.TemporaryDirectory() as outside:

            outside_path = Path(outside) / "outside.csv"

            outside_path.write_text(

                "x\n1\n",

                encoding="utf-8",

            )



            traversal_path = (

                self.root / ".." / Path(outside).name / "outside.csv"

            )



            with self.assertRaises(PermissionError):

                self.registry.execute(

                    "inspect_csv",

                    {"path": str(traversal_path)},

                )



    def test_inspect_csv_rejects_non_csv(self):

        text_path = self.root / "sample.txt"

        text_path.write_text(

            "not csv",

            encoding="utf-8",

        )



        with self.assertRaises(ValueError):

            self.registry.execute(

                "inspect_csv",

                {"path": str(text_path)},

            )



    @patch(

        "src.agent.tools.load_config",

        return_value={

            "environment": "local",

            "llm": {

                "provider": "lm_studio",

                "model": "qwen-test",

            },

            "agent": {

                "enabled": True,

                "model": "gemma-test",

            },

            "security": {

                "allow_cloud_fallback": False,

            },

        },

    )

    def test_get_project_status(self, mock_config):

        result = self.registry.execute(

            "get_project_status",

            {},

        )



        self.assertEqual(result["environment"], "local")

        self.assertEqual(result["provider"], "lm_studio")

        self.assertEqual(

            result["configured_chat_model"],

            "qwen-test",

        )

        self.assertTrue(result["agent_enabled"])

        self.assertEqual(

            result["configured_agent_model"],

            "gemma-test",

        )

        self.assertFalse(result["cloud_fallback_enabled"])

        self.assertEqual(result["registered_tool_count"], 3)



        mock_config.assert_called_once()





if __name__ == "__main__":

    unittest.main()
