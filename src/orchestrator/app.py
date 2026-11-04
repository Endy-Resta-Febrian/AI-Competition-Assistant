from pathlib import Path

from src.core.config import load_config
from src.dataset.inspector import inspect_csv, inspect_directory
from src.router.lm_studio_client import LMStudioClient


class CompetitionAssistant:
    def __init__(self):
        self.config = load_config()
        llm = self.config["llm"]

        self.client = LMStudioClient(
            base_url=llm["base_url"],
            model=llm["model"],
            timeout=llm.get("timeout_seconds", 120)
        )

    def status(self):
        print("\n=== AI COMPETITION ASSISTANT ===")
        print(f"Environment : {self.config['environment']}")
        print(f"Provider    : {self.config['llm']['provider']}")
        print(f"Model       : {self.config['llm']['model']}")
        print("Cloud       : Disabled")

        try:
            models = self.client.list_models()
            print("LM Studio   : Connected")
            print("Available models:")
            for model in models:
                print(f"  - {model}")
        except Exception as error:
            print(f"LM Studio   : Not available ({error})")

    def inspect(self, target):
        path = Path(target).expanduser()

        if path.is_file():
            result = inspect_csv(path)
        elif path.is_dir():
            result = inspect_directory(path)
        else:
            raise FileNotFoundError(f"Path not found: {path}")

        print("\n=== DATASET INSPECTION ===")
        for key, value in result.items():
            print(f"{key}: {value}")

    def ask_multiline(self):
        print("\nMode input panjang aktif.")
        print("Tempel atau tulis prompt dalam beberapa baris.")
        print("Ketik /send pada baris tersendiri untuk mengirim.")
        print("Ketik /cancel untuk membatalkan.\n")

        lines = []

        while True:
            try:
                line = input("... ")

                if line.strip() == "/send":
                    break

                if line.strip() == "/cancel":
                    print("Prompt dibatalkan.")
                    return

                lines.append(line)

            except (KeyboardInterrupt, EOFError):
                print("\nInput dibatalkan.")
                return

        message = "\n".join(lines).strip()

        if not message:
            print("Prompt kosong. Tidak dikirim.")
            return

        print("\nMengirim seluruh prompt ke LM Studio...")

        try:
            response = self.client.chat(message)
            print(f"\nAssistant > {response}")
        except Exception as error:
            print(f"\nLocal model error: {error}")

    def run(self):
        print("\nAI Competition Assistant")
        print("Ketik /help untuk melihat perintah.")
        print("Ketik /quit untuk keluar.")

        while True:
            try:
                command = input("\nYou > ").strip()

                if not command:
                    continue

                if command == "/quit":
                    print("Assistant stopped.")
                    break

                if command == "/help":
                    print("""
Perintah:
  /help             Menampilkan bantuan
  /status           Memeriksa koneksi dan model lokal
  /inspect PATH     Memeriksa CSV atau isi folder
  /ask              Memulai input prompt multiline
  /quit             Keluar

Mode multiline:
  Tulis atau tempel prompt sebanyak yang diperlukan.
  /send             Mengirim seluruh prompt sekaligus.
  /cancel           Membatalkan prompt.

Contoh:
  /inspect multiple_linear_regression_dataset.csv
""")
                    continue

                if command == "/status":
                    self.status()
                    continue

                if command == "/ask":
                    self.ask_multiline()
                    continue

                if command.startswith("/inspect "):
                    target = command[len("/inspect "):].strip().strip('"')
                    self.inspect(target)
                    continue

                try:
                    response = self.client.chat(command)
                    print(f"\nAssistant > {response}")
                except Exception as error:
                    print(f"\nLocal model error: {error}")

            except (KeyboardInterrupt, EOFError):
                print("\nAssistant stopped.")
                break
            except Exception as error:
                print(f"\nError: {error}")