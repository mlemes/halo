# SPDX-License-Identifier: Apache-2.0
"""Put ``fund_terms/eval`` on ``sys.path`` so ``fteval`` imports from a plain checkout.

Every module here starts with ``import _paths  # noqa``; nothing is installed, and the evaluation
package stays read-only.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _find_eval_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "fund_terms" / "eval"
        if (candidate / "fteval").is_dir():
            return candidate
    return REPO_ROOT / "fund_terms" / "eval"


EVAL_DIR = _find_eval_dir()

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
