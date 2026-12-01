"""Download an explicitly selected public asset; never downloads on import.

Run from the repository root. Archives are deliberately not auto-extracted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen


def main():
    manifest = json.loads(Path(__file__).with_name("downloads.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=sorted(manifest))
    parser.add_argument("--root", default=".", help="Repository/data staging root")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    item = manifest[args.asset]
    dst = Path(args.root).resolve() / item["target"]
    if not dst.exists():
        if args.check_only:
            raise FileNotFoundError(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        print(f"Downloading {args.asset} to {part}", flush=True)
        with urlopen(item["url"], timeout=120) as response, part.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        verify(part, item)
        part.replace(dst)
    digest = verify(dst, item)
    receipt = {"asset": args.asset, "url": item["url"], "file": item["target"],
               "bytes": dst.stat().st_size, "sha256": digest}
    dst.with_name(dst.name + ".receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(f"Verified: {dst}")
    if item.get("extract_to"):
        print(f"Extract archive under: {Path(args.root).resolve() / item['extract_to']}")


def verify(path, item):
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"Unexpected size for {path}: expected {item['bytes']} bytes")
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
    if item.get("md5") and md5.hexdigest() != item["md5"]:
        raise ValueError(f"Published MD5 mismatch: {path}")
    if item.get("sha256") and sha.hexdigest() != item["sha256"]:
        raise ValueError(f"Published SHA-256 mismatch: {path}")
    return sha.hexdigest()


if __name__ == "__main__":
    main()
