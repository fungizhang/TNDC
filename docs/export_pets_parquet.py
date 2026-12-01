"""Recreate the recorded OxfordPets numeric .image paths from pinned parquet rows.

Images are copied as encoded bytes, without decoding/re-encoding or sorting.
Requires pyarrow. Does not download anything and never uses a GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path


EXPECTED = {
    "train": (3680, 377611203, "b9ff432b33c77f4b50014684f25686a1cd523090686571743a6b7a257af27422"),
    "test": (3669, 412654113, "0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754"),
}


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True, choices=EXPECTED)
    p.add_argument("--parquet", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="Directory receiving 0.image, 1.image, ...")
    p.add_argument("--reference-manifest", type=Path, help="Optional archived manifest; checks labels and class ordering")
    args = p.parse_args()
    count, size, digest = EXPECTED[args.split]
    if args.parquet.stat().st_size != size or sha_file(args.parquet) != digest:
        raise ValueError("Parquet differs from the pinned paper input; no images exported")
    import pyarrow.parquet as pq
    table = pq.read_table(args.parquet)
    if table.num_rows != count:
        raise ValueError(f"Expected {count} rows, found {table.num_rows}")
    schema = json.loads(table.schema.metadata[b"huggingface"])
    classes = schema["info"]["features"]["label"]["names"]
    labels = table.column("label").to_pylist()
    if len(classes) != 37 or any(y is None or y < 0 or y >= 37 for y in labels):
        raise ValueError("Unexpected OxfordPets class count or label IDs")
    norm = lambda names: [n.replace("_", " ").lower() for n in names]
    if args.reference_manifest:
        ref = json.loads(args.reference_manifest.read_text(encoding="utf8"))
        old_labels = next(ref[k] for k in ("y", "clean_labels", "labels") if k in ref)
        old_classes = next(ref[k] for k in ("classes", "class_names") if k in ref)
        if labels != old_labels or norm(classes) != norm(old_classes):
            raise ValueError("Parquet labels/class order differ from the archived manifest")
    if args.split == "train":
        identity = json.loads(Path(__file__).with_name("pets_train_index.json").read_text())
        if [(r["index"], r["label"], r["image_id"]) for r in identity["rows"]] != [
            (i, y, name) for i, (y, name) in enumerate(zip(labels, table.column("image_id").to_pylist()))
        ]:
            raise ValueError("Train row identity differs from the release index")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    # batch iteration keeps the additional byte-copy memory bounded.
    i = 0
    for batch in table.to_batches(max_chunksize=64):
        for row in batch.to_pylist():
            encoded = row["image"]["bytes"]
            path = args.output / f"{i}.image"
            sha = hashlib.sha256(encoded).hexdigest()
            if path.exists():
                if sha_file(path) != sha:
                    raise ValueError(f"Existing image has different contents: {path}")
            else:
                path.write_bytes(encoded)
            records.append({"index": i, "file": path.name, "label": row["label"],
                            "image_id": row["image_id"], "sha256": sha})
            i += 1
    receipt = {"source": "timm/oxford-iiit-pet", "revision": "089695c834a7deb60505b7cc506672db1c31a6aa",
               "split": args.split, "parquet_sha256": digest, "count": count,
               "classes": classes, "records": records}
    (args.output / "export_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(f"Verified {count} byte-preserved images in {args.output.resolve()}")


if __name__ == "__main__":
    main()
