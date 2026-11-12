"""The settings of the language model, and the two rules they must obey.

CLAUDE.md, rule 1: zero running cost. Inference happens only on this machine.

  1. The host must be a loopback address written as a number: 127.0.0.1 or
     [::1]. Not a name (not even "localhost": a name is looked up, and a
     look-up can be pointed anywhere), not another address, no user:password
     part, no path, no https to somewhere else.
  2. The model must be a local one pinned by an exact tag. Ollama also offers
     "cloud" models that run on its servers: any model name containing "cloud"
     is refused. A missing tag or "latest" is refused too, because the model
     behind such a name can change (decision D-4).

Both rules are checked when an LLMConfig is created, by whatever means, so an
object with a forbidden host or model cannot exist. The client checks once
more against what the server reports (ollama.py).

The file is TOML with one table:

    [llm]
    host = "http://127.0.0.1:11434"
    model = "qwen3.5:9b-q4_K_M"
    ...
"""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from phantom_alpha.data.config import ConfigError

LOOPBACK_ADDRESSES = ("127.0.0.1", "::1")
# name:tag, with only the characters model names are made of.
_MODEL_PATTERN = re.compile(r"[A-Za-z0-9._/-]+:[A-Za-z0-9._-]+")
_TEXT_KEYS = ("host", "model", "keep_alive")
_WHOLE_NUMBER_KEYS = ("num_ctx", "propose_max_tokens", "reflect_max_tokens", "retries")
_NUMBER_KEYS = ("temperature", "timeout_s")


@dataclass(frozen=True)
class LLMConfig:
    """Settings of the model client. Creating one checks every field (ConfigError).

    host                 base address of the Ollama server
    model                exact model tag
    temperature          sampling temperature, 0 to 2
    num_ctx              size of the context window in tokens
    propose_max_tokens   limit on the length of a strategy reply
    reflect_max_tokens   limit on the length of a reflection
    timeout_s            seconds to wait for one reply
    retries              how many times a failed call is repeated (0 to 5)
    keep_alive           how long the server keeps the model in memory, e.g. "30m"
    """

    host: str
    model: str
    temperature: float
    num_ctx: int
    propose_max_tokens: int
    reflect_max_tokens: int
    timeout_s: float
    retries: int
    keep_alive: str

    def __post_init__(self) -> None:
        check_host(self.host)
        check_model(self.model)
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigError(f"temperature must be between 0 and 2, got {self.temperature}")
        if self.num_ctx < 1:
            raise ConfigError(f"num_ctx must be positive, got {self.num_ctx}")
        for name in ("propose_max_tokens", "reflect_max_tokens"):
            value = getattr(self, name)  # getattr(obj, "x") is obj.x with the name as a text
            if not 1 <= value < self.num_ctx:
                raise ConfigError(
                    f"{name} must be at least 1 and smaller than num_ctx ({self.num_ctx}), "
                    f"got {value}"
                )
        if not self.timeout_s > 0.0:
            raise ConfigError(f"timeout_s must be positive, got {self.timeout_s}")
        if not 0 <= self.retries <= 5:
            raise ConfigError(f"retries must be between 0 and 5, got {self.retries}")
        if not self.keep_alive:
            raise ConfigError("keep_alive must not be empty")


def _host_problem(host: str) -> str | None:
    """What is wrong with `host`, or None if it is the loopback address."""
    try:
        parts = urlsplit(host)
        _port = parts.port  # reading it raises ValueError if the port is not a number
    except ValueError:
        return "it is not a well-formed address"
    if parts.scheme != "http":
        return "it must start with http://"
    if parts.username is not None or parts.password is not None:
        return "it must not contain a user name or a password"
    if parts.hostname not in LOOPBACK_ADDRESSES:
        return f"{parts.hostname!r} is not 127.0.0.1 or [::1]"
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return "it must not contain a path or a query"
    return None


def check_host(host: str) -> None:
    """Raise ConfigError unless `host` is http://127.0.0.1[:port] or http://[::1][:port]."""
    problem = _host_problem(host)
    if problem is not None:
        raise ConfigError(
            f"host {host!r} is refused: {problem}. The model server must be this machine, "
            "given as the loopback address in numbers, for example http://127.0.0.1:11434"
        )


def check_model(model: str) -> None:
    """Raise ConfigError unless `model` is a pinned, local model tag."""
    if "cloud" in model.lower():
        raise ConfigError(
            f"model {model!r} is refused: cloud models run on Ollama's servers, and this "
            "project runs inference on this machine only"
        )
    if not _MODEL_PATTERN.fullmatch(model):
        raise ConfigError(
            f"model {model!r} is refused: it must be written name:tag with an exact tag, "
            "for example qwen3.5:9b-q4_K_M"
        )
    if model.rsplit(":", 1)[1] == "latest":
        raise ConfigError(
            f"model {model!r} is refused: 'latest' can be re-pointed to another model; "
            "pin an exact tag"
        )


def load_llm_config(path: Path) -> LLMConfig:
    """Read the [llm] table of a TOML file. Unknown or missing keys are errors."""
    try:
        with path.open("rb") as handle:  # tomllib wants the file opened in binary mode
            raw = tomllib.load(handle)
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} is not valid TOML: {error}") from error
    table = raw.get("llm")
    if not isinstance(table, dict):
        raise ConfigError(f"{path}: the [llm] table is missing")
    where = f"{path} [llm]"

    known = _TEXT_KEYS + _WHOLE_NUMBER_KEYS + _NUMBER_KEYS
    for key in table:
        if key not in known:
            raise ConfigError(f"{where}: unknown key '{key}'; the keys are {', '.join(known)}")
    for key in known:
        if key not in table:
            raise ConfigError(f"{where}: missing '{key}'")
    for key in _TEXT_KEYS:
        if not isinstance(table[key], str):
            raise ConfigError(f"{where}: '{key}' must be a text, got {table[key]!r}")
    # bool is a subclass of int in Python, so it is excluded explicitly.
    for key in _WHOLE_NUMBER_KEYS:
        if isinstance(table[key], bool) or not isinstance(table[key], int):
            raise ConfigError(f"{where}: '{key}' must be a whole number, got {table[key]!r}")
    for key in _NUMBER_KEYS:
        if isinstance(table[key], bool) or not isinstance(table[key], (int, float)):
            raise ConfigError(f"{where}: '{key}' must be a number, got {table[key]!r}")
    return LLMConfig(
        host=table["host"],
        model=table["model"],
        temperature=float(table["temperature"]),
        num_ctx=table["num_ctx"],
        propose_max_tokens=table["propose_max_tokens"],
        reflect_max_tokens=table["reflect_max_tokens"],
        timeout_s=float(table["timeout_s"]),
        retries=table["retries"],
        keep_alive=table["keep_alive"],
    )
