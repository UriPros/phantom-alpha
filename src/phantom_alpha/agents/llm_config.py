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

from dataclasses import dataclass
from pathlib import Path

LOOPBACK_ADDRESSES = ("127.0.0.1", "::1")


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
        raise NotImplementedError


def check_host(host: str) -> None:
    """Raise ConfigError unless `host` is http://127.0.0.1[:port] or http://[::1][:port]."""
    raise NotImplementedError


def check_model(model: str) -> None:
    """Raise ConfigError unless `model` is a pinned, local model tag."""
    raise NotImplementedError


def load_llm_config(path: Path) -> LLMConfig:
    """Read the [llm] table of a TOML file. Unknown or missing keys are errors."""
    raise NotImplementedError
