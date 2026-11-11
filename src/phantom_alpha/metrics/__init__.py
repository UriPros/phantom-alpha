"""Performance metrics.

Eight small pure functions: numbers in, one number out. The package imports
nothing from the rest of the project (PLAN.md section 3), so it can be read,
tested and reviewed on its own. conventions.py states the rules they all follow;
docs/METRICS.md explains what each one measures and why it is defined that way.

The lines below re-export the functions so that other code can write
`from phantom_alpha.metrics import sharpe` without knowing which file each
function lives in.
"""

from phantom_alpha.metrics.activity import exposure, turnover
from phantom_alpha.metrics.conventions import ZERO_TOLERANCE
from phantom_alpha.metrics.performance import (
    cagr,
    calmar,
    max_drawdown,
    sharpe,
    sortino,
    volatility,
)

# __all__ lists the public names of the package, like `public` in Java.
__all__ = [
    "ZERO_TOLERANCE",
    "cagr",
    "calmar",
    "exposure",
    "max_drawdown",
    "sharpe",
    "sortino",
    "turnover",
    "volatility",
]
