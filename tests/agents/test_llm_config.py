"""The model settings: only this machine, only a pinned local model (CLAUDE.md rule 1)."""

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from phantom_alpha.agents.llm_config import LLMConfig, check_host, check_model, load_llm_config
from phantom_alpha.data.config import ConfigError

REPOSITORY = Path(__file__).resolve().parents[2]

GOOD: dict[str, Any] = {
    "host": "http://127.0.0.1:11434",
    "model": "qwen3.5:9b-q4_K_M",
    "temperature": 0.7,
    "num_ctx": 8192,
    "propose_max_tokens": 400,
    "reflect_max_tokens": 300,
    "timeout_s": 180.0,
    "retries": 2,
    "keep_alive": "30m",
}


def write_config(path: Path, **changes: Any) -> Path:
    """A TOML file with the [llm] table made of GOOD and `changes` (None removes a key)."""
    values = {**GOOD, **changes}
    lines = ["[llm]"]
    for key, value in values.items():
        if value is None:
            continue
        lines.append(f'{key} = "{value}"' if isinstance(value, str) else f"{key} = {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- the host ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "http://127.0.0.1:11434",
        "http://127.0.0.1:11434/",
        "http://127.0.0.1",
        "http://[::1]:11434",
    ],
)
def test_the_loopback_address_is_accepted(host: str) -> None:
    check_host(host)  # does not raise


@pytest.mark.parametrize(
    "host",
    [
        "http://localhost:11434",  # a name: it is looked up, and a look-up can point anywhere
        "http://0.0.0.0:11434",  # every interface of the machine, not only loopback
        "http://192.168.1.10:11434",  # another machine on the network
        "http://10.0.0.5:11434",
        "https://ollama.com",  # Ollama's own servers
        "https://127.0.0.1:11434",  # only plain http to the loopback address is expected
        "http://127.0.0.1@evil.example:11434",  # "127.0.0.1" here is a user name
        "http://127.0.0.1:11434@evil.example",
        "http://user:secret@127.0.0.1:11434",  # this machine, but with credentials in the address
        "http://user@127.0.0.1:11434",
        "http://127.0.0.1.evil.example:11434",  # a name that merely starts like the address
        "http://evil.example/127.0.0.1",
        "http://127.0.0.1:11434/v1/proxy",  # a path: not the server itself
        "http://127.0.0.1:11434?to=evil.example",
        "http://127.1:11434",  # short forms of the address are not the address as written
        "http://2130706433:11434",  # 127.0.0.1 as one number
        "http://127.0.0.2:11434",
        "http://[::2]:11434",
        "ftp://127.0.0.1",
        "127.0.0.1:11434",  # no scheme
        "http://127.0.0.1:port",
        "http://",
        "",
    ],
)
def test_any_other_host_is_refused(host: str) -> None:
    with pytest.raises(ConfigError, match="host"):
        check_host(host)


# --- the model ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["qwen3.5:9b-q4_K_M", "qwen3.5:4b-q4_K_M", "library/gemma4:12b"])
def test_a_model_pinned_by_an_exact_tag_is_accepted(model: str) -> None:
    check_model(model)


@pytest.mark.parametrize(
    "model",
    [
        "qwen3.5:cloud",  # runs on Ollama's servers
        "gpt-oss:120b-cloud",
        "qwen3-coder:480b-CLOUD",
        "cloud/qwen3.5:9b",
        "qwen3.5",  # no tag: means "latest"
        "qwen3.5:latest",  # a tag that can be re-pointed
        "qwen3.5:",
        ":9b",
        "qwen3.5:9b q4",
        "qwen3.5:9b;rm",
        "",
    ],
)
def test_a_cloud_model_or_an_unpinned_one_is_refused(model: str) -> None:
    with pytest.raises(ConfigError, match="model"):
        check_model(model)


# --- the config object -------------------------------------------------------------------


def test_a_config_cannot_be_created_with_a_forbidden_host_or_model() -> None:
    # Not only the file loader checks: the object itself cannot exist otherwise.
    LLMConfig(**GOOD)
    with pytest.raises(ConfigError, match="host"):
        LLMConfig(**{**GOOD, "host": "http://192.168.1.10:11434"})
    with pytest.raises(ConfigError, match="model"):
        LLMConfig(**{**GOOD, "model": "gpt-oss:120b-cloud"})
    with pytest.raises(ConfigError, match="host"):
        dataclasses.replace(LLMConfig(**GOOD), host="https://ollama.com")


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": -0.1},
        {"temperature": 2.5},
        {"num_ctx": 0},
        {"propose_max_tokens": 0},
        {"reflect_max_tokens": 0},
        {"propose_max_tokens": 8192},  # leaves no room for a prompt
        {"timeout_s": 0.0},
        {"retries": -1},
        {"retries": 6},
        {"keep_alive": ""},
    ],
    ids=lambda change: next(iter(change)),
)
def test_senseless_values_are_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=next(iter(change))):
        LLMConfig(**{**GOOD, **change})


# --- the file ----------------------------------------------------------------------------


def test_the_committed_config_is_the_pinned_local_benchmark_model() -> None:
    config = load_llm_config(REPOSITORY / "configs" / "llm.toml")
    assert config == LLMConfig(**GOOD)
    assert isinstance(config.timeout_s, float)  # 180 in the file is read as 180.0


def test_the_loader_reads_the_llm_table(tmp_path: Path) -> None:
    path = write_config(tmp_path / "llm.toml", model="qwen3.5:4b-q4_K_M", retries=0)
    config = load_llm_config(path)
    assert config.model == "qwen3.5:4b-q4_K_M" and config.retries == 0
    assert config.host == "http://127.0.0.1:11434"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"host": "http://localhost:11434"}, "host"),
        ({"host": "https://ollama.com"}, "host"),
        ({"model": "qwen3.5:cloud"}, "model"),
        ({"model": "qwen3.5:latest"}, "model"),
        ({"model": None}, "model"),  # a missing key
        ({"host": None}, "host"),
        ({"temperature": "hot"}, "temperature"),  # a text where a number belongs
        ({"num_ctx": 8192.5}, "num_ctx"),
        (
            {"api_key": "sk-123"},
            "api_key",
        ),  # an unknown key: a typo, or something that has no place here
    ],
)
def test_the_loader_refuses_a_bad_file(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_llm_config(write_config(tmp_path / "llm.toml", **change))


def test_a_missing_file_or_table_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_llm_config(tmp_path / "none.toml")
    other = tmp_path / "other.toml"
    other.write_text("[data]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="llm"):
        load_llm_config(other)
    broken = tmp_path / "broken.toml"
    broken.write_text("[llm\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="TOML"):
        load_llm_config(broken)
