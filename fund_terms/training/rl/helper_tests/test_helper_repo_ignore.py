# SPDX-License-Identifier: Apache-2.0
"""Every Modal image that mounts the checkout must exclude local secrets."""
import re
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[1] / "modal_app.py").read_text(encoding="utf-8")


def test_repo_ignore_excludes_env():
    ignore = re.search(r"REPO_IGNORE = \[(.*?)\]", SOURCE, re.S).group(1)
    assert '".env"' in ignore and '"**/.env"' in ignore and '"**/.env.*"' in ignore and '".git"' in ignore


def test_every_checkout_mount_uses_repo_ignore():
    mounts = re.findall(r"add_local_dir\(\s*str\(REPO\),\s*remote_path=REMOTE_REPO(,\s*ignore=REPO_IGNORE)?\s*\)", SOURCE)
    assert len(mounts) == 3
    assert all(mounts)
    assert SOURCE.count("add_local_dir(") == 3
