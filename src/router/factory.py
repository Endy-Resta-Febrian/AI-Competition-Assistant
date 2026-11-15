from collections.abc import Mapping
from ipaddress import ip_address
from math import isfinite
from numbers import Real
from urllib.parse import urlsplit

from src.router.lm_studio_client import LMStudioClient
from src.router.ollama_client import OllamaClient


def validate_local_base_url(base_url):
    """Accept HTTP(S) endpoints bound to localhost or loopback IPs only."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("LLM base_url must be a non-empty string.")

    try:
        parsed = urlsplit(base_url.strip())
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid LLM base_url: {exc}") from exc

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("LLM base_url must use HTTP or HTTPS.")

    if not parsed.netloc or not hostname:
        raise ValueError("LLM base_url must include a valid hostname.")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Credentials must not be embedded in LLM base_url.")

    if parsed.query or parsed.fragment:
        raise ValueError("LLM base_url must not contain a query or fragment.")

    if port is not None and not 1 <= port <= 65535:
        raise ValueError("LLM base_url port must be between 1 and 65535.")

    normalized_host = hostname.lower()

    is_localhost = normalized_host == "localhost"

    try:
        is_loopback_ip = ip_address(normalized_host).is_loopback
    except ValueError:
        is_loopback_ip = False

    if not (is_localhost or is_loopback_ip):
        raise ValueError(
            "Non-local LLM endpoints are blocked. "
            "Use localhost, 127.0.0.1, or ::1."
        )

    return base_url.strip().rstrip("/")


def create_llm_client(config):
    """Create the explicitly configured local inference client."""
    if not isinstance(config, Mapping):
        raise TypeError("LLM configuration must be a mapping.")

    provider = config.get("provider")
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("LLM provider must be configured.")

    provider = provider.strip().lower()

    if provider not in {"lm_studio", "ollama"}:
        raise ValueError(
            f"Unsupported local LLM provider: {provider}. "
            "Supported providers: lm_studio, ollama."
        )

    base_url = validate_local_base_url(config.get("base_url"))

    model = config.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("LLM model must be a non-empty string.")

    default_timeout = 120 if provider == "lm_studio" else 90
    timeout = config.get("timeout_seconds", default_timeout)

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, Real)
        or not isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("LLM timeout_seconds must be a finite positive number.")

    arguments = {
        "base_url": base_url,
        "model": model.strip(),
        "timeout": float(timeout),
    }

    if provider == "lm_studio":
        return LMStudioClient(**arguments)

    return OllamaClient(**arguments)
