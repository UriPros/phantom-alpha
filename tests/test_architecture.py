"""Architecture rules, enforced by reading the source code of the package.

Nothing here runs project code. Each source file is parsed into a syntax tree
with the standard-library `ast` module (the same tree the Python compiler
builds) and the tree is searched for things the project forbids:

1. A lower layer importing a higher one (PLAN.md section 3).
2. Relative imports, which would make rule 1 harder to check and to read.
3. eval / exec / compile / dynamic imports / pickle anywhere (CLAUDE.md).
4. Filesystem, process or network modules inside the DSL package (CLAUDE.md).
5. Reading the clock anywhere but in cli.py (CLAUDE.md: "only cli.py reads the
   clock"). Everything else is given a clock as a parameter.
6. The global random state, anywhere. Randomness comes from a generator
   created from an explicit seed: random.Random(seed) or np.random.default_rng(seed).

Every rule has two kinds of test: one that scans the real source tree, and one
that feeds the checker a deliberately bad snippet and requires it to complain.
A checker that has never caught anything proves nothing.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = "phantom_alpha"
PACKAGE_DIR = Path(__file__).resolve().parents[1] / "src" / PACKAGE

# Lower number = lower layer. A layer may import layers with a smaller number.
LAYER_RANK = {"data": 0, "engine": 1, "dsl": 2, "agents": 3, "bench": 4}
# Packages that import nothing from the project. Any layer may import `metrics`.
NO_PROJECT_IMPORTS = {"metrics", "demo_data"}
KNOWN_PACKAGES = set(LAYER_RANK) | NO_PROJECT_IMPORTS

FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__"}
FORBIDDEN_METHOD_CALLS = {"import_module"}  # importlib.import_module(...)
FORBIDDEN_MODULES = {"pickle", "cPickle", "marshal", "shelve", "dill"}
# Rule 5. `time` holds the clocks and sleep(); the three method names are how
# datetime and date read the current moment.
CLOCK_MODULES = {"time"}
CLOCK_METHOD_CALLS = {"now", "utcnow", "today"}
# Rule 6. The only things that may be called on the `random` module and on
# numpy's random module: constructors of a generator with its own state.
RANDOM_ALLOWED = {"Random"}
NUMPY_RANDOM_ALLOWED = {"default_rng"}
DSL_FORBIDDEN_MODULES = {
    "os", "subprocess", "socket", "ssl", "shutil", "pathlib", "tempfile",
    "urllib", "http", "ftplib", "smtplib", "httpx", "requests", "aiohttp",
}  # fmt: skip


def layer_of(path: Path) -> str:
    """'engine' for .../phantom_alpha/engine/backtest.py, '' for top-level files like cli.py."""
    parts = path.relative_to(PACKAGE_DIR).parts
    return parts[0] if len(parts) > 1 else ""


def imported_modules(tree: ast.Module) -> list[tuple[str, int]]:
    """Every imported module name in the file as (dotted name, relative level).

    `import a.b`            -> ("a.b", 0)
    `from a.b import c`     -> ("a.b", 0) and ("a.b.c", 0)   (c may itself be a module)
    `from ..engine import x` -> level 2, a relative import
    """
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):  # ast.walk visits every node of the tree, in no special order
        if isinstance(node, ast.Import):
            found.extend((alias.name, 0) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            found.append((base, node.level))
            found.extend((f"{base}.{alias.name}", node.level) for alias in node.names)
    return found


def import_violations(layer: str, source: str) -> list[str]:
    """Layering problems in one source file that belongs to `layer` ('' = top level)."""
    problems: list[str] = []
    for name, level in imported_modules(ast.parse(source)):
        if level > 0:
            problems.append(f"relative import of '{name}'")
            continue
        parts = name.split(".")
        if parts[0] != PACKAGE or len(parts) < 2:
            continue  # not a project import, or the package root itself
        target = parts[1]
        if target not in KNOWN_PACKAGES and target != "cli":
            continue  # a name imported from the package root, e.g. __version__
        if layer == "" or target == layer:
            continue  # top-level modules (the CLI) may import any layer
        allowed = layer in LAYER_RANK and (
            target == "metrics" or (target in LAYER_RANK and LAYER_RANK[target] < LAYER_RANK[layer])
        )
        if not allowed:
            problems.append(f"layer '{layer}' imports '{PACKAGE}.{target}'")
    return sorted(set(problems))


def construct_violations(layer: str, source: str) -> list[str]:
    """Forbidden calls and modules in one source file that belongs to `layer`."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Name) and function.id in FORBIDDEN_CALLS:
                problems.append(f"call to {function.id}()")
            if isinstance(function, ast.Attribute) and function.attr in FORBIDDEN_METHOD_CALLS:
                problems.append(f"call to .{function.attr}()")
            if layer == "dsl" and isinstance(function, ast.Name) and function.id == "open":
                problems.append("call to open() in the DSL package")
            if isinstance(function, ast.Attribute):
                owner = function.value
                if layer != "" and function.attr in CLOCK_METHOD_CALLS:
                    problems.append(f"call to .{function.attr}() reads the clock outside cli.py")
                # random.shuffle(...), random.seed(...): the module's hidden global generator.
                if (
                    isinstance(owner, ast.Name)
                    and owner.id == "random"
                    and function.attr not in RANDOM_ALLOWED
                ):
                    problems.append(
                        f"call to random.{function.attr}() uses the global random state"
                    )
                # np.random.rand(...), numpy.random.seed(...): numpy's global generator.
                if (
                    isinstance(owner, ast.Attribute)
                    and owner.attr == "random"
                    and isinstance(owner.value, ast.Name)
                    and owner.value.id in ("np", "numpy")
                    and function.attr not in NUMPY_RANDOM_ALLOWED
                ):
                    problems.append(
                        f"call to np.random.{function.attr}() uses the global random state"
                    )
    for name, _level in imported_modules(tree):
        parts = name.split(".")
        top = parts[0]
        if top in FORBIDDEN_MODULES:
            problems.append(f"import of '{top}'")
        if layer == "dsl" and top in DSL_FORBIDDEN_MODULES:
            problems.append(f"import of '{top}' in the DSL package")
        if layer != "" and top in CLOCK_MODULES:
            problems.append(f"import of '{top}' outside cli.py")
        # `from random import shuffle` would hide the module name from the check above.
        if top == "random" and len(parts) == 2 and parts[1] not in RANDOM_ALLOWED:
            problems.append(f"import of random.{parts[1]} (global random state)")
    return sorted(set(problems))


def source_files() -> list[Path]:
    return sorted(PACKAGE_DIR.rglob("*.py"))


# --- the real source tree ----------------------------------------------------


def test_source_tree_is_found() -> None:
    # Guards the tests below: scanning zero files would pass for the wrong reason.
    assert (PACKAGE_DIR / "__init__.py").is_file()
    assert len(source_files()) >= 2


def test_every_package_directory_is_a_known_layer() -> None:
    # A new directory must be given a place in the layering before it can exist.
    directories = {p.name for p in PACKAGE_DIR.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert directories <= KNOWN_PACKAGES  # `<=` on sets means "is a subset of"


def test_no_layer_imports_a_higher_layer() -> None:
    problems = {
        str(path.relative_to(PACKAGE_DIR)): found
        for path in source_files()
        if (found := import_violations(layer_of(path), path.read_text(encoding="utf-8")))
    }
    assert problems == {}


def test_no_forbidden_constructs() -> None:
    problems = {
        str(path.relative_to(PACKAGE_DIR)): found
        for path in source_files()
        if (found := construct_violations(layer_of(path), path.read_text(encoding="utf-8")))
    }
    assert problems == {}


# --- the checkers must catch planted violations ------------------------------


# parametrize runs the same test once per tuple: (layer, source code, allowed?)
@pytest.mark.parametrize(
    ("layer", "source", "allowed"),
    [
        ("engine", "from phantom_alpha.data.snapshot import load_snapshot", True),
        ("engine", "from phantom_alpha.engine.costs import CostModel", True),
        ("engine", "from phantom_alpha.metrics import sharpe", True),
        ("bench", "import phantom_alpha.agents.loop", True),
        ("engine", "from phantom_alpha import __version__", True),
        ("", "from phantom_alpha.bench import protocol", True),
        ("engine", "import numpy as np", True),
        ("data", "from phantom_alpha.engine import backtest", False),
        ("data", "from phantom_alpha import engine", False),
        ("engine", "import phantom_alpha.dsl.interpret", False),
        ("dsl", "from phantom_alpha.agents.loop import run_research", False),
        ("agents", "from phantom_alpha.bench.protocol import freeze", False),
        ("metrics", "from phantom_alpha.engine import backtest", False),
        ("metrics", "from phantom_alpha.data import snapshot", False),
        ("demo_data", "from phantom_alpha.data import snapshot", False),
        ("engine", "from phantom_alpha.cli import main", False),
        ("engine", "from ..data import snapshot", False),
        ("engine", "from . import costs", False),
        # An import hidden inside a function is still an import.
        ("data", "def f():\n    from phantom_alpha.bench import protocol\n", False),
    ],
)
def test_import_checker(layer: str, source: str, allowed: bool) -> None:
    assert (import_violations(layer, source) == []) is allowed


@pytest.mark.parametrize(
    ("layer", "source", "allowed"),
    [
        ("engine", "import numpy as np\nx = np.zeros(3)", True),
        ("engine", "import re\npattern = re.compile('a+')", True),  # not the builtin compile()
        ("data", "from pathlib import Path\nopen('x')", True),  # files are the data layer's job
        ("engine", "eval('1 + 1')", False),
        ("engine", "exec('x = 1')", False),
        ("engine", "compile('1', 'f', 'eval')", False),
        ("engine", "__import__('os')", False),
        ("engine", "import importlib\nimportlib.import_module('os')", False),
        ("engine", "import pickle", False),
        ("agents", "from pickle import loads", False),
        ("dsl", "import os", False),
        ("dsl", "import os.path", False),
        ("dsl", "from subprocess import run", False),
        ("dsl", "import socket", False),
        ("dsl", "import urllib.request", False),
        ("dsl", "from pathlib import Path", False),
        ("dsl", "open('strategy.json')", False),
        # Rule 5: the clock. Allowed in cli.py (layer ""), nowhere else.
        ("", "import time\nstarted = time.perf_counter()", True),
        ("", "from datetime import UTC, datetime\nstamp = datetime.now(UTC)", True),
        ("data", "from datetime import date\nstart = date(2005, 1, 3)", True),  # a date, not today
        ("agents", "import time", False),
        ("agents", "from time import sleep", False),
        ("engine", "import time as clock", False),
        ("agents", "from datetime import datetime\nstamp = datetime.now()", False),
        ("bench", "import datetime\nstamp = datetime.datetime.utcnow()", False),
        ("data", "from datetime import date\nstamp = date.today()", False),
        # Rule 6: the global random state. Forbidden everywhere, cli.py included.
        ("dsl", "import random\nrng = random.Random(7)\nx = rng.random()", True),
        ("data", "import numpy as np\nrng = np.random.default_rng(7)\nx = rng.random(3)", True),
        ("data", "import numpy as np\ndef f(rng: np.random.Generator) -> None: ...", True),
        ("agents", "import random\nx = random.random()", False),
        ("agents", "import random\nrandom.seed(7)", False),
        ("", "import random\nrandom.shuffle([1, 2])", False),
        ("agents", "from random import choice", False),
        ("engine", "import numpy as np\nx = np.random.rand(3)", False),
        ("engine", "import numpy\nnumpy.random.seed(7)", False),
    ],
)
def test_construct_checker(layer: str, source: str, allowed: bool) -> None:
    assert (construct_violations(layer, source) == []) is allowed
