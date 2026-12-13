"""Pins and preparation requirements for the audited SFT release."""

from pathlib import Path

DATASET_REPO = "gambitech/fund-terms-review-sft-audited-3486"
DATASET_REVISION = "73f53b42554826c7451a8137bd59b792b331b747"
PREPARED_DIR = Path("/data/sft_audited")
MAX_LENGTH = 98304
SPLIT_COUNTS = {"train": 3486, "validation": 300}
SPLIT_SHA256 = {
    "train": "e35e0faa128a6b9cdba59f408f92a9aeb91ce8bb9b0fe34df05876a6fe8d1bba",
    "validation": "6e11c608133ea0cd0cbd81e6f442f1577211b62ad9670ad31b190ef9068d0b27",
}


def validate_settings(max_length: int, limit: int | None = None, eval_cases: int = 0) -> None:
    """Require the fixed width and both complete splits."""
    if max_length != MAX_LENGTH:
        raise ValueError(f"audited SFT requires --max-length {MAX_LENGTH}")
    if limit is not None or eval_cases != 0:
        raise ValueError("audited SFT requires every row: omit --limit and use --eval-cases 0")
