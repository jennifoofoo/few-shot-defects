"""Build the non-VisA training image manifest with SHA-256 hashes and VisA duplicate check.

uv run python src/build_train_manifest.py --data-root data --out results/distill_v2/train_manifest.json
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ALLOWED_COCO_LICENSES = {4, 5, 7, 8}
VISA_CATEGORIES = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)


def assert_no_visa(paths):
    """Raise if any training path points into VisA."""
    bad = [p for p in paths if "visa" in Path(p).parts or any(c in Path(p).parts for c in VISA_CATEGORIES)]
    if bad:
        raise ValueError(f"VisA images are not allowed in training manifest: {bad[:5]}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64(path: Path) -> int:
    """64-bit difference hash for near-duplicate screening."""
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (gray[:, 1:] > gray[:, :-1]).reshape(-1)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hash_one(path: Path):
    return file_sha256(path), dhash64(path)


def collect_sources(data_root: Path):
    coco_ann = data_root / "coco/annotations/instances_val2017.json"
    ann = json.loads(coco_ann.read_text())
    coco_dir = data_root / "coco/val2017"
    coco_files = sorted(
        str((coco_dir / im["file_name"]).relative_to(data_root.parent))
        for im in ann["images"]
        if im["license"] in ALLOWED_COCO_LICENSES and (coco_dir / im["file_name"]).is_file()
    )

    caltech_dir = data_root / "caltech101/101_ObjectCategories"
    caltech_files = sorted(str(p.relative_to(data_root.parent)) for p in caltech_dir.rglob("*.jpg") if p.is_file())

    tudo_dir = data_root / "tudobonus/all_img"
    tudo_files = sorted(str(p.relative_to(data_root.parent)) for p in tudo_dir.rglob("*.jpg") if p.is_file())

    sources = [
        {
            "id": "coco_val2017",
            "name": "COCO val2017 (CC BY 2.0, CC BY-SA 2.0, public domain)",
            "license": "CC BY 2.0 / CC BY-SA 2.0 / Public Domain",
            "paths": coco_files,
        },
        {
            "id": "caltech101",
            "name": "Caltech-101",
            "license": "CC BY 4.0 (https://data.caltech.edu/records/mzrjq-6wc02)",
            "paths": caltech_files,
        },
        {
            "id": "tudobonus",
            "name": "TudoBonus",
            "license": "CC BY 4.0 (https://huggingface.co/datasets/TudoBonus/tudobonus)",
            "paths": tudo_files,
        },
    ]
    all_paths = [p for s in sources for p in s["paths"]]
    assert_no_visa(all_paths)
    return sources


def check_visa_duplicates(train_hashes, train_dhashes, train_paths, visa_root: Path, max_hamming=4):
    visa_paths = sorted(
        p
        for p in visa_root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "Masks" not in p.parts
    )
    if not visa_paths:
        raise FileNotFoundError(f"No VisA images in {visa_root}")
    with ThreadPoolExecutor(max_workers=8) as ex:
        visa_res = list(ex.map(hash_one, visa_paths))

    train_sha_set = set(train_hashes)
    train_dh = np.array(train_dhashes, dtype=np.uint64)

    exact = []
    near = []
    for vp, (vsha, vdh) in zip(visa_paths, visa_res):
        if vsha in train_sha_set:
            exact.append(str(vp.relative_to(visa_root.parent.parent)))
        xor = np.bitwise_xor(train_dh, np.uint64(vdh))
        # Count the differing bits
        bytes_view = xor.view(np.uint8).reshape(-1, 8)
        lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        ham = lut[bytes_view].sum(axis=1)
        min_h = int(ham.min())
        if min_h <= max_hamming:
            idx = int(ham.argmin())
            near.append(
                {"visa": str(vp.relative_to(visa_root.parent.parent)), "train": train_paths[idx], "hamming": min_h}
            )

    return {
        "visa_images_checked": len(visa_paths),
        "max_hamming_threshold": max_hamming,
        "exact_duplicates": len(exact),
        "exact_examples": exact[:10],
        "near_duplicates": len(near),
        "near_examples": near[:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/distill_v2/train_manifest.json"))
    ap.add_argument("--max-hamming", type=int, default=4)
    args = ap.parse_args()

    repo_root = args.data_root.resolve().parent
    sources = collect_sources(args.data_root.resolve())
    entries = []
    abs_paths = []
    for s in sources:
        for rel in s["paths"]:
            entries.append({"path": rel, "source": s["id"]})
            abs_paths.append(repo_root / rel)

    with ThreadPoolExecutor(max_workers=8) as ex:
        hashed = list(ex.map(hash_one, abs_paths))

    train_hashes = [h[0] for h in hashed]
    train_dhashes = [h[1] for h in hashed]
    for e, sha in zip(entries, train_hashes):
        e["sha256"] = sha

    dup_report = check_visa_duplicates(
        train_hashes, train_dhashes, [e["path"] for e in entries], args.data_root.resolve() / "visa", args.max_hamming
    )

    manifest_hash = hashlib.sha256("\n".join(f"{e['path']}:{e['sha256']}" for e in entries).encode()).hexdigest()

    out = {
        "manifest_sha256": manifest_hash,
        "total_images": len(entries),
        "sources": [
            {"id": s["id"], "name": s["name"], "license": s["license"], "count": len(s["paths"])} for s in sources
        ],
        "visa_duplicate_check": dup_report,
        "images": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {args.out}: {len(entries)} images, manifest_sha256={manifest_hash[:12]}...")
    print("Duplicate check:", json.dumps(dup_report, indent=2))


if __name__ == "__main__":
    main()
