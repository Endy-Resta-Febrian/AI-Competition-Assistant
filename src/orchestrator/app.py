"""The terminal assistant: start-up, status and the command loop.

The commands themselves live in ``data_commands``, ``stage_commands`` and
``chat_commands``; ``help_text`` holds the text of ``/help``.
"""

from src.agent.loop import AgentLoop
from src.agent.tools import create_default_tool_registry as _base_create_default_tool_registry
from src.core.config import load_config
from src.orchestrator.chat_commands import ChatCommandsMixin
from src.orchestrator.code_commands import handle_code_command
from src.orchestrator.command_arguments import (
    parse_dataset_intelligence,
    parse_eda,
    parse_regression,
    parse_spec_path,
)
from src.orchestrator.data_commands import DataCommandsMixin
from src.orchestrator.file_routing import handle_auto_command, route_file_message
from src.orchestrator.help_text import HELP_TEXT
from src.orchestrator.model_commands import (
    ensure_task_model,
    handle_model_command,
    setup_model_switching,
)
from src.orchestrator.reason_commands import handle_reason_command
from src.orchestrator.stage_commands import StageCommandsMixin
from src.orchestrator.vision_commands import handle_vision_command, vision_auto_applies
from src.router.conversation import ConversationManager
from src.router.factory import create_llm_client
from src.run_log import tracker


def create_default_tool_registry(*args, **kwargs):
    """Default agent registry plus the read-only CSV data tools (src/agent/data_tools.py)."""
    registry = _base_create_default_tool_registry(*args, **kwargs)
    if hasattr(registry, "allowed_roots") and hasattr(registry, "names"):
        try:
            from src.agent.data_tools import register_data_tools

            register_data_tools(registry)
        except Exception as error:  # never stop the assistant from starting
            print(f"[agent] Tool data CSV tidak dimuat: {error}")
    return registry


def _attempt(label, action, command=None):
    """Run a command; a failure is printed and the loop goes on.

    With ``command`` the score or the error is also kept by src/run_log.
    """
    try:
        if command:
            name, _, arguments = command.partition(" ")
            tracker.call(name, arguments, action)
        else:
            action()
    except Exception as error:
        print(f"\n{label} error: {error}")


class CompetitionAssistant(DataCommandsMixin, StageCommandsMixin, ChatCommandsMixin):
    def __init__(self):
        self.config = load_config()
        # Per-task model profiles (config/models.json); None when the file is absent.
        self.config, self.model_switcher = setup_model_switching(self.config)
        llm = self.config["llm"]

        # Main conversational model (Qwen).
        self.client = create_llm_client(llm)
        self.conversation = ConversationManager(self.client)

        # Agent model is configured independently (Gemma).
        agent_config = self.config.get("agent", {})

        if not isinstance(agent_config, dict):
            raise TypeError("Agent configuration must be an object.")

        enabled = agent_config.get("enabled", False)

        if not isinstance(enabled, bool):
            raise TypeError("agent.enabled must be a boolean.")

        self.agent_enabled = enabled
        self.agent = None
        self.agent_client = None
        self.agent_registry = None

        if self.agent_enabled:
            agent_provider = agent_config.get("provider", "lm_studio")

            if agent_provider != "lm_studio":
                raise ValueError(
                    "Agent Loop currently requires the LM Studio provider."
                )

            agent_model = agent_config.get("model")

            if not isinstance(agent_model, str) or not agent_model.strip():
                raise ValueError(
                    "agent.model must be a non-empty string."
                )

            agent_llm_config = {
                "provider": agent_provider,
                "base_url": agent_config.get(
                    "base_url",
                    llm["base_url"],
                ),
                "model": agent_model.strip(),
                "timeout_seconds": agent_config.get(
                    "timeout_seconds",
                    llm.get("timeout_seconds", 120),
                ),
            }

            self.agent_client = create_llm_client(agent_llm_config)

            if not callable(
                getattr(self.agent_client, "chat_completion", None)
            ):
                raise TypeError(
                    "Agent provider must support structured chat completion."
                )

            self.agent_registry = create_default_tool_registry(
                include_multimodal=True,
                include_model_discovery=True,
                include_model_recommendation=True,
                include_model_installation=True,
                include_shared_training=True,
                include_prediction_submission=True,
                include_experiments=True,
                include_knowledge=True,
                include_crosstest=True,
                include_ui=True,
                include_task=True,
            )

            self.agent = AgentLoop(
                client=self.agent_client,
                registry=self.agent_registry,
                max_steps=agent_config.get("max_steps", 6),
                max_tool_calls=agent_config.get("max_tool_calls", 8),
                max_turns=agent_config.get("max_turns", 10),
                max_tool_result_chars=agent_config.get(
                    "max_tool_result_chars",
                    12000,
                ),
            )

    def status(self):
        print("\n=== AI COMPETITION ASSISTANT ===")
        print(f"Environment : {self.config['environment']}")

        provider = self.config["llm"]["provider"].strip().lower()
        provider_labels = {
            "lm_studio": "LM Studio",
            "ollama": "Ollama",
        }
        provider_label = provider_labels.get(provider, provider)

        print(f"Provider    : {provider_label}")
        print(f"Model       : {self.config['llm']['model']}")
        print("Cloud       : Disabled")

        if getattr(self, "agent_enabled", False):
            agent_config = self.config["agent"]
            print("Agent       : Enabled")
            print(f"Agent Model : {agent_config['model']}")
        else:
            print("Agent       : Disabled")

        try:
            models = self.client.list_models()
            print(f"{provider_label} : Connected")
            print("Available models:")

            for model in models:
                print(f"  - {model}")

        except Exception as error:
            print(f"{provider_label} : Not available ({error})")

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
                    from src.integrations.auto_vault import on_quit  # Phase 20.1
                    on_quit()
                    print("Assistant stopped.")
                    break

                if not self._run_command(command):
                    self._chat(command)

            except (KeyboardInterrupt, EOFError):
                print("\nAssistant stopped.")
                break

            except Exception as error:
                print(f"\nError: {error}")

    def _run_command(self, command):
        """Run a slash command; False when the text is a chat message.

        The names stay literal here because the chat page reads this file to
        know which commands exist (``terminal_commands`` in src/ui/chat.py).
        """
        name, _, arguments = command.partition(" ")
        arguments = arguments.strip()
        bare = command == name

        if command == "/help":
            print(HELP_TEXT)
        elif command == "/status":
            self.status()
        elif command == "/history":
            self.show_history()
        elif command == "/reset":
            self.conversation.reset()
            print("Riwayat percakapan sesi ini telah dihapus.")
        elif command == "/ask":
            self.ask_multiline()
        elif command == "/agent":
            self.ask_agent_multiline()
        elif command == "/agent-history":
            self.show_agent_history()
        elif command == "/agent-reset":
            self.reset_agent()
        elif name == "/agent":
            _attempt("Agent", lambda: self.run_agent(arguments))
        elif name == "/vault":
            from src.integrations.auto_vault import handle_command  # Phase 20.1
            handle_command(arguments)
        elif name == "/auto":
            handle_auto_command(self, arguments)
        elif name == "/code":
            handle_code_command(self, arguments)
        elif name == "/reason":
            handle_reason_command(self, arguments)
        elif name == "/vision":
            handle_vision_command(self, arguments)
        elif name == "/model":
            handle_model_command(self, arguments)
        elif name == "/multimodal":
            self.run_multimodal(arguments)
        elif name == "/model-discovery":
            self.run_model_discovery(arguments)
        elif name == "/model-recommend":
            self.run_model_recommendation(arguments)
        elif name == "/model-install":
            self.run_model_installation(arguments)
        elif name == "/shared-training":
            self.run_shared_training(arguments)
        elif name == "/submission":
            self.run_prediction_submission(arguments)
        elif name == "/experiments":
            self.run_experiments(arguments)
        elif name == "/knowledge":
            self.run_knowledge(arguments)
        elif name == "/crosstest":
            self.run_crosstest(arguments)
        elif name == "/ui":
            self.run_ui(arguments)
        elif name == "/log":
            self.run_log(arguments)
        elif name == "/task":
            self.run_task(arguments)
        elif command == "/technical-evaluation":
            print("Gunakan: /technical-evaluation PATH_TO_SPEC.json")
        elif name == "/technical-evaluation":
            _attempt("Technical evaluation", lambda: (
                self.run_technical_evaluation(parse_spec_path(arguments))), command)
        elif command == "/competition":
            print("Gunakan: /competition PATH_TO_SPEC.json")
        elif name == "/competition":
            _attempt("Competition", lambda: (
                self.run_competition(parse_spec_path(arguments))), command)
        elif command == "/regression":
            print("Gunakan: /regression PATH --target COLUMN")
        elif name == "/regression":
            _attempt("Regression", lambda: (
                self.run_regression(*parse_regression(arguments))), command)
        elif command == "/dataset-intelligence":
            print(
                "Gunakan: /dataset-intelligence PATH [--target COLUMN] "
                "[--task-type classification|regression]"
            )
        elif name == "/dataset-intelligence":
            _attempt("Dataset Intelligence", lambda: (
                self._dataset_intelligence(arguments)), command)
        elif name == "/inspect" and not bare:
            _attempt("Inspection", lambda: self.inspect(arguments.strip('"')), command)
        elif name == "/eda" and not bare:
            _attempt("EDA", lambda: self._eda(arguments), command)
        else:
            return False
        return True

    def _dataset_intelligence(self, arguments):
        file_path, target, task_type = parse_dataset_intelligence(arguments)
        self.run_dataset_intelligence(
            file_path, target=target, task_type=task_type
        )

    def _eda(self, arguments):
        file_path, target, task_type = parse_eda(arguments)
        self.run_eda(file_path, target=target, task_type=task_type)

    def _chat(self, message):
        try:
            if vision_auto_applies(self, message):
                handle_vision_command(self, message)
                return

            if route_file_message(self, message):
                return

            ensure_task_model(self, "code")
            response = self.conversation.send(message)
            print(f"\nAssistant > {response}")
        except Exception as error:
            print(f"\nLocal model error: {error}")
