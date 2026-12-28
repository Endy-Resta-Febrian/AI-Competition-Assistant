import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from src import main as start


class TestViewChoice(unittest.TestCase):
    def run_main(self, argv=(), tty=False, answers=()):
        with patch.object(start, "run_terminal", return_value=0) as terminal, \
                patch.object(start, "run_web", return_value=0) as web, \
                patch.object(start, "run_classic", return_value=0) as classic, \
                patch("sys.stdin") as stdin, patch("builtins.input", side_effect=list(answers)), \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            stdin.isatty.return_value = tty
            out.isatty = lambda: tty
            code = start.main(list(argv))
        self.terminal_options = terminal.call_args
        return code, terminal.call_count, web.call_args, classic.call_count

    def test_a_pipe_always_gets_the_plain_terminal(self):
        # The chat page starts "python -m src.main" this way.
        self.assertEqual(self.run_main(), (0, 0, None, 1))

    def test_menu(self):
        self.assertEqual(self.run_main(tty=True, answers=[""])[1], 1)
        self.assertEqual(self.run_main(tty=True, answers=["9", "2"])[2].args, ([],))
        self.assertEqual(self.run_main(tty=True, answers=["klasik"])[3], 1)
        self.assertEqual(self.run_main(tty=True, answers=[EOFError()]), (0, 0, None, 0))

    def test_named_view(self):
        self.assertEqual(self.run_main(["terminal", "--root", "D"])[1], 1)
        self.assertEqual(self.terminal_options.args, (["--root", "D"],))
        self.assertEqual(self.run_main(["klasik", "--root", "D"])[0], 2)
        self.assertEqual(self.run_main(["web", "--port", "9"])[2].args, (["--port", "9"],))
        self.assertEqual(self.run_main(["lain"]), (2, 0, None, 0))

    def test_missing_package_is_explained(self):
        with patch.object(start, "find_spec", return_value=None), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(start.run_terminal(), 2)
        self.assertIn("textual", err.getvalue())


if __name__ == "__main__":
    unittest.main()
