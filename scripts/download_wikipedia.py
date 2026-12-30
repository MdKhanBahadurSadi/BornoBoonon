"""Download and clean Bengali Wikipedia (proposal section 5.1).

    python scripts/download_wikipedia.py --out data/raw/bnwiki.txt
    python scripts/download_wikipedia.py --limit 2000   # quick test run

Source: Wikimedia dumps (CC BY-SA -- keep attribution if you publish a
model or dataset derived from it). If the cleaned bnwiki text alone falls
short of the proposal's 100-200 MB target, add other openly licensed
Bengali text files and point prepare_data.py at the folder.
Only article namespace (ns=0), non-redirect, mostly-Bengali pages are kept.
"""
from __future__ import annotations

import argparse
import bz2
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DOC_SEPARATOR, clean_wikitext, is_mostly_bengali  # noqa: E402

DUMP_URL = "https://dumps.wikimedia.org/bnwiki/latest/bnwiki-latest-pages-articles.xml.bz2"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"Already downloaded: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...")
    # Wikimedia rejects requests without a descriptive User-Agent (403).
    request = urllib.request.Request(
        url, headers={"User-Agent": "BornoBoonon/1.0 (Bengali LM research project)"})
    with urllib.request.urlopen(request) as response, dest.open("wb") as fh:
        done = 0
        while chunk := response.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            print(f"\r  {done / 1e6:.0f} MB", end="")
    print(f"\nSaved {dest} ({dest.stat().st_size / 1e6:.0f} MB)")


def extract(dump_path: Path, out_path: Path, limit: int | None) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = seen = 0
    with bz2.open(dump_path, "rb") as raw, out_path.open("w", encoding="utf-8") as out:
        for _, elem in ET.iterparse(raw, events=("end",)):
            if not elem.tag.endswith("}page"):
                continue
            seen += 1
            ns = elem.findtext(".//{*}ns")
            redirect = elem.find(".//{*}redirect")
            text = elem.findtext(".//{*}revision/{*}text") or ""
            elem.clear()
            if ns != "0" or redirect is not None or not text:
                continue
            cleaned = clean_wikitext(text)
            if len(cleaned) < 200 or not is_mostly_bengali(cleaned):
                continue
            if kept:
                out.write(DOC_SEPARATOR)
            out.write(cleaned)
            kept += 1
            if kept % 1000 == 0:
                print(f"  kept {kept:,} articles (seen {seen:,})")
            if limit and kept >= limit:
                break
    return kept


def main() -> None:
    ap = argparse.ArgumentParser(description="Download + clean Bengali Wikipedia")
    ap.add_argument("--url", default=DUMP_URL)
    ap.add_argument("--dump", default="data/raw/bnwiki-latest-pages-articles.xml.bz2")
    ap.add_argument("--out", default="data/raw/bnwiki.txt")
    ap.add_argument("--limit", type=int, default=None, help="stop after N articles")
    args = ap.parse_args()
    download(args.url, Path(args.dump))
    kept = extract(Path(args.dump), Path(args.out), args.limit)
    size_mb = Path(args.out).stat().st_size / 1e6
    print(f"Done: {kept:,} articles, {size_mb:.1f} MB cleaned text -> {args.out}")


if __name__ == "__main__":
    main()
