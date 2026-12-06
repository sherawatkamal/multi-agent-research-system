"""Download pinned pages of the public GitLab handbook for local evaluation.

The repository's license (MIT) is worded for software and does not clearly cover handbook prose,
so the pages are fetched on demand instead of being redistributed here. ``corpus.lock.json``
records checksums, so every run uses identical text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import httpx

COMMIT = "28ae6b00c1474f6f7a903a7cf3c8a36a1963edb6"
RAW = (
    f"https://gitlab.com/gitlab-com/content-sites/handbook/-/raw/{COMMIT}/content/handbook/{{}}.md"
)
ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "data/corpus.lock.json"
PAGES = {
    "history": "company/history",
    "public-company": "company/being-a-public-company",
    "mission": "company/mission",
    "vision": "company/vision",
    "stewardship": "company/stewardship",
    "still-a-startup": "company/still-a-startup",
    "kpis": "company/kpis",
    "cadence": "company/cadence",
    "offsite": "company/offsite/_index",
    "all-remote": "company/culture/all-remote/_index",
    "time-off-types": "people-group/time-off-and-absence/time-off-types",
    "compensation": "total-rewards/compensation/_index",
    "hiring": "hiring/_index",
    "leadership": "leadership/_index",
    "ceo": "ceo/_index",
    "security": "security/_index",
    "product": "product/_index",
    "marketing": "marketing/_index",
    "all-company-meetings": "company/gitlab-all-company-meetings",
    "china-licensing": "company/faq-gitlab-licensing-technology-to-independent-chinese-company",
    "amas": "company/amas",
    "operating-principles": "company/operating-principles/_index",
    "finance": "finance/_index",
    "support": "support/_index",
}


def clean(raw: str) -> tuple[str, str]:
    title = re.search(r"^title:\s*[\"']?(.+?)[\"']?\s*$", raw, re.MULTILINE)
    text = re.sub(r"\A---\n.*?\n---\n", "", raw, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->|{{[<%].*?[>%]}}|<[^>\n]+>", "", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)\s]*\)", r"\1", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    return (title.group(1) if title else ""), re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/corpus")
    parser.add_argument("--update-lock", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    entries = {}
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for doc_id, path in PAGES.items():
            response = client.get(RAW.format(path))
            response.raise_for_status()
            title, text = clean(response.text)
            (args.out / f"{doc_id}.md").write_text(text, encoding="utf-8")
            url = "https://handbook.gitlab.com/handbook/" + path.removesuffix("_index").strip("/")
            entries[doc_id] = {
                "title": title,
                "url": url + "/",
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
    if args.update_lock:
        payload = {"source_commit": COMMIT, "documents": entries}
        LOCK.write_text(json.dumps(payload, indent=2) + "\n")
    elif json.loads(LOCK.read_text())["documents"] != entries:
        print("the downloaded pages differ from data/corpus.lock.json", file=sys.stderr)
        return 1
    print(f"{len(entries)} documents ready in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
