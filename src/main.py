"""Start the assistant: ``python -m src.main [terminal | web | klasik]``.

terminal  full-screen view with the graph (src/tui); it answers like the chat page
web       the local chat page (src/ui/chat.py)
klasik    the plain line-by-line terminal

The options of terminal and web may follow, e.g. --root "D:\\data".

Without a name, a person at a terminal gets a menu. Programs that send their
commands through a pipe, such as the chat page, always get the plain terminal.
"""

import sys
from importlib.util import find_spec

MENU = """
AI Competition Assistant - pilih tampilan:

  1. Terminal  chat dengan graph di samping
  2. Web       halaman chat di browser
  3. Klasik    terminal baris biasa
"""
VIEWS = {"1": "terminal", "2": "web", "3": "klasik"}


def choose():
    print(MENU)
    while True:
        answer = input("Pilihan [1]: ").strip().lower() or "1"
        view = VIEWS.get(answer, answer)
        if view in VIEWS.values():
            return view
        print("Ketik 1, 2, atau 3.")


def run_terminal(options=()):
    if find_spec("textual") is None:
        print("Tampilan terminal butuh paket textual. Pasang dengan:\n"
              f'  "{sys.executable}" -m pip install -r requirements.txt', file=sys.stderr)
        return 2
    from src.tui.app import main as tui
    return tui(options)


def run_web(options):
    from src.ui.chat import main as web
    return web(options)


def run_classic():
    from src.orchestrator.app import CompetitionAssistant
    CompetitionAssistant().run()
    return 0


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments:
        view, options = arguments[0].lower(), arguments[1:]
        if view not in VIEWS.values() or (options and view == "klasik"):
            print("Gunakan: python -m src.main [terminal [opsi] | web [opsi] | klasik]", file=sys.stderr)
            return 2
    elif sys.stdin.isatty() and sys.stdout.isatty():
        try:
            view, options = choose(), []
        except (KeyboardInterrupt, EOFError):
            print()
            return 0
    else:
        view, options = "klasik", []

    if view == "terminal":
        return run_terminal(options)
    if view == "web":
        return run_web(options)
    return run_classic()


if __name__ == "__main__":
    sys.exit(main())
