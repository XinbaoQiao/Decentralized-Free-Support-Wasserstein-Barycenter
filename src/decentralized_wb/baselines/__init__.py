"""Paper-oriented decentralized Wasserstein barycenter baseline runners.

Baseline modules are intentionally loaded on demand.  This keeps a minimal
installation usable when only one controlled baseline is distributed.
"""

from decentralized_wb.baselines.common import BaselineRunResult

__all__ = [
    "BaselineRunResult",
]
