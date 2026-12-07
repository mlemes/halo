"""Rewrite the reviewer prompt (messages[0]) of an assembled dataset with the current template.

Used on 2026-12-06 to add the answer schema to prompts assembled before it existed, without the
generation receipts. A prompt is template_header + rest, where rest = context + document + date
and is unchanged. For each case it checks old == old_header + rest and writes new_header + rest,
so the result equals what assemble.py would render with the current template. Answers
(messages[1]) and all other fields are copied unchanged.

Usage: python3 -m casegen.reprompt OLD_DATASET_DIR NEW_DATASET_DIR
"""
import json
import sys
from pathlib import Path

from casegen import prompts

OLD_HEADERS = {
    "BR": prompts.REVIEWER_PT.split("10. overall:")[0] + "\n[CONTEXTO REGULATÓRIO]\n",
    "US": prompts.REVIEWER_EN.split("10. overall:")[0] + "\n[REGULATORY CONTEXT]\n",
}
NEW_HEADERS = {
    "BR": prompts.REVIEWER_PT.split("{context}")[0].replace("{{", "{").replace("}}", "}"),
    "US": prompts.REVIEWER_EN.split("{context}")[0].replace("{{", "{").replace("}}", "}"),
}


def main(old_dir: str, new_dir: str) -> None:
    old, new = Path(old_dir), Path(new_dir)
    new.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        n = 0
        with open(old / f"{split}.jsonl", encoding="utf-8") as src, open(new / f"{split}.jsonl", "w", encoding="utf-8") as dst:
            for line in src:
                if not line.strip():
                    continue
                case = json.loads(line)
                text = case["messages"][0]["content"]
                head = OLD_HEADERS[case["country"]]
                if not text.startswith(head):
                    raise SystemExit(f"{split} {case['id']}: prompt does not start with the old template")
                case["messages"][0]["content"] = NEW_HEADERS[case["country"]] + text[len(head):]
                dst.write(json.dumps(case, ensure_ascii=False) + "\n")
                n += 1
        print(f"{split}: {n} cases")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
