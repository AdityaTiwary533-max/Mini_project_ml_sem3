"""Download and validate project datasets for Project 100.

Datasets handled:
1. Fashion-MNIST (via Keras, saved once as .npz so the app needs no TensorFlow).
2. Polyvore Outfits subset (Stylique/Polyvore via snapshot_download + HTTP Range
   extraction of only the configured 5k-10k item subset).
3. DeepFashion (optional manual download into data/deepfashion/, skipped if absent).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import random
import struct
import sys
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import requests

# Allow running directly via `python data/download_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DEEPFASHION_DIR,
    FASHION_MNIST_PATH,
    POLYVORE_REPO_ID,
    POLYVORE_SUBSET_DIR,
    POLYVORE_SUBSET_SIZE,
    RANDOM_SEED,
    RAW_POLYVORE_DIR,
    ensure_directories,
)

# Map Polyvore semantic categories to our wardrobe optimizer categories
POLYVORE_TO_WARDROBE_TYPE = {
    "tops": "top",
    "all-body": "top",
    "bottoms": "bottom",
    "shoes": "footwear",
    "outerwear": "jacket",
}


def download_fashion_mnist(output_path: Path = FASHION_MNIST_PATH) -> dict:
    """Download Fashion-MNIST once with Keras and store as compressed .npz."""
    if output_path.exists():
        data = np.load(output_path)
        return {
            "status": "cached",
            "train_count": int(len(data["x_train"])),
            "test_count": int(len(data["x_test"])),
            "path": str(output_path),
        }

    # Import Keras only inside this training-prep helper so deployment never needs it
    from keras.datasets import fashion_mnist

    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    return {
        "status": "downloaded",
        "train_count": int(len(x_train)),
        "test_count": int(len(x_test)),
        "path": str(output_path),
    }


def _load_polyvore_categories(categories_csv: Path) -> dict:
    """Load Polyvore category_id -> (fine_name, wardrobe_type) mapping."""
    mapping = {}
    with categories_csv.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 3:
                continue
            cat_id = row[0].strip()
            fine_name = row[1].strip()
            semantic = row[2].strip().lower()
            wardrobe_type = POLYVORE_TO_WARDROBE_TYPE.get(semantic)
            if wardrobe_type:
                mapping[cat_id] = (fine_name, wardrobe_type)
    return mapping


def _snapshot_polyvore_metadata(raw_dir: Path, max_attempts: int = 2) -> Path:
    """Fetch Stylique/Polyvore metadata and split files via snapshot_download."""
    from huggingface_hub import snapshot_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    needed = [
        raw_dir / "categories.csv",
        raw_dir / "polyvore_item_metadata.json",
        raw_dir / "disjoint" / "train.json",
        raw_dir / "disjoint" / "valid.json",
        raw_dir / "disjoint" / "test.json",
    ]
    if all(p.exists() for p in needed):
        return raw_dir

    patterns = [
        "categories.csv",
        "polyvore_item_metadata.json",
        "disjoint/train.json",
        "disjoint/valid.json",
        "disjoint/test.json",
    ]
    last_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            snapshot_download(
                repo_id=POLYVORE_REPO_ID,
                repo_type="dataset",
                local_dir=str(raw_dir),
                allow_patterns=patterns,
            )
            return raw_dir
        except Exception as exc:
            last_error = exc
            print(f"[Polyvore] Metadata attempt {attempt}/{max_attempts} failed: {exc}")
            if attempt < max_attempts:
                time.sleep(2)

    raise RuntimeError(f"Could not download {POLYVORE_REPO_ID} metadata: {last_error}")


def _parse_zip_central_directory(cd_bytes: bytes) -> dict[str, dict]:
    """Parse ZIP/Zip64 central directory records keyed by item stem."""
    lookup: dict[str, dict] = {}
    pos = 0
    total_len = len(cd_bytes)

    while pos + 46 <= total_len:
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _sig,
            _vmade,
            _vneed,
            _flag,
            method,
            _mtime,
            _mdate,
            crc,
            comp_sz,
            uncomp_sz,
            fn_len,
            ex_len,
            cm_len,
            _disk,
            _iattr,
            _eattr,
            offset,
        ) = struct.unpack("<IHHHHHHIIIHHHHHII", cd_bytes[pos : pos + 46])

        name = cd_bytes[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        extra = cd_bytes[pos + 46 + fn_len : pos + 46 + fn_len + ex_len]
        pos += 46 + fn_len + ex_len + cm_len

        if offset == 0xFFFFFFFF or comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                eid, esz = struct.unpack("<HH", extra[ep : ep + 4])
                if eid == 0x0001:
                    vals = extra[ep + 4 : ep + 4 + esz]
                    vp = 0
                    if uncomp_sz == 0xFFFFFFFF:
                        uncomp_sz = struct.unpack("<Q", vals[vp : vp + 8])[0]
                        vp += 8
                    if comp_sz == 0xFFFFFFFF:
                        comp_sz = struct.unpack("<Q", vals[vp : vp + 8])[0]
                        vp += 8
                    if offset == 0xFFFFFFFF:
                        offset = struct.unpack("<Q", vals[vp : vp + 8])[0]
                        vp += 8
                    break
                ep += 4 + esz

        lower = name.lower()
        if lower.endswith((".jpg", ".jpeg", ".png")) and "/." not in lower:
            stem = Path(name).stem
            lookup[stem] = {
                "name": name,
                "method": method,
                "crc": crc,
                "comp_sz": comp_sz,
                "offset": offset,
            }
    return lookup


def _ensure_zip_central_directory(raw_dir: Path, zip_url: str) -> bytes:
    """Load cached ZIP central directory bytes or fetch only the CD tail via HTTP Range."""
    cd_cache = raw_dir / "images_cd.bin"
    if cd_cache.exists() and cd_cache.stat().st_size > 1000:
        return cd_cache.read_bytes()

    tail_resp = requests.get(zip_url, headers={"Range": "bytes=-65536"}, timeout=30)
    tail_resp.raise_for_status()
    tail = tail_resp.content
    pos = tail.rfind(b"PK\x05\x06")
    if pos == -1:
        raise RuntimeError("Could not locate ZIP End of Central Directory in images.zip")

    _sig, _d, _cd, _ed, _et, cd_size, cd_offset, _cl = struct.unpack(
        "<IHHHHIIH", tail[pos : pos + 22]
    )
    cd_resp = requests.get(
        zip_url,
        headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"},
        timeout=120,
    )
    cd_resp.raise_for_status()
    cd_cache.write_bytes(cd_resp.content)
    return cd_resp.content


def _decode_zip_entry_bytes(raw_slice: bytes, entry: dict) -> bytes | None:
    """Extract and CRC-verify one ZIP entry from its local-header byte slice."""
    if len(raw_slice) < 30 or raw_slice[:4] != b"PK\x03\x04":
        return None
    fn_len, ex_len = struct.unpack("<HH", raw_slice[26:30])
    data_start = 30 + fn_len + ex_len
    comp_data = raw_slice[data_start : data_start + entry["comp_sz"]]
    if len(comp_data) < entry["comp_sz"]:
        return None

    try:
        if entry["method"] == 0:
            payload = comp_data
        elif entry["method"] == 8:
            payload = zlib.decompress(comp_data, -zlib.MAX_WBITS)
        else:
            return None
    except zlib.error:
        return None

    if (zlib.crc32(payload) & 0xFFFFFFFF) != entry["crc"]:
        return None
    return payload


def _select_polyvore_subset(
    raw_dir: Path,
    valid_stems: set[str],
    subset_size: int,
    seed: int,
) -> tuple[dict, list]:
    """Select balanced outfits up to subset_size unique items across disjoint splits."""
    cat_map = _load_polyvore_categories(raw_dir / "categories.csv")
    with (raw_dir / "polyvore_item_metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    split_files = {
        "train": raw_dir / "disjoint" / "train.json",
        "valid": raw_dir / "disjoint" / "valid.json",
        "test": raw_dir / "disjoint" / "test.json",
    }

    # Keep proportional representation from train, valid, and test splits
    split_quotas = {
        "train": int(subset_size * 0.70),
        "valid": int(subset_size * 0.15),
        "test": subset_size - int(subset_size * 0.70) - int(subset_size * 0.15),
    }

    rng = random.Random(seed)
    selected_items: dict = {}
    selected_outfits: list = []

    for split_name, split_path in split_files.items():
        if not split_path.exists():
            continue
        with split_path.open("r", encoding="utf-8") as handle:
            outfits = json.load(handle)
        rng.shuffle(outfits)

        split_items_added = 0
        quota = split_quotas[split_name]

        for outfit in outfits:
            valid_ids = []
            for entry in outfit.get("items", []):
                iid = str(entry.get("item_id", ""))
                if iid not in valid_stems:
                    continue
                meta = metadata.get(iid)
                if not meta:
                    continue
                if str(meta.get("category_id", "")) not in cat_map:
                    continue
                valid_ids.append(iid)

            if len(valid_ids) < 2:
                continue

            for iid in valid_ids:
                if iid not in selected_items:
                    meta = metadata[iid]
                    fine_name, wardrobe_type = cat_map[str(meta["category_id"])]
                    selected_items[iid] = {
                        "item_id": iid,
                        "type": wardrobe_type,
                        "fine_category": fine_name,
                        "title": meta.get("title") or meta.get("url_name") or fine_name,
                        "description": meta.get("description", ""),
                        "image_rel": f"images/{iid}.jpg",
                    }
                    split_items_added += 1

            selected_outfits.append(
                {
                    "set_id": str(outfit.get("set_id", "")),
                    "split": split_name,
                    "item_ids": valid_ids,
                }
            )
            if split_items_added >= quota or len(selected_items) >= subset_size:
                break

    return selected_items, selected_outfits


def _materialize_images_from_local_or_range(
    raw_dir: Path,
    subset_dir: Path,
    selected_items: dict,
    zip_lookup: dict[str, dict],
    zip_url: str,
) -> dict[str, dict]:
    """Extract subset images from full images.zip, cached partial zip, or HTTP Range."""
    images_out_dir = subset_dir / "images"
    images_out_dir.mkdir(parents=True, exist_ok=True)

    full_zip = raw_dir / "images.zip"
    if full_zip.exists():
        with zipfile.ZipFile(full_zip, "r") as archive:
            for iid in selected_items:
                target = images_out_dir / f"{iid}.jpg"
                if not target.exists():
                    with archive.open(zip_lookup[iid]["name"]) as src, target.open("wb") as dst:
                        dst.write(src.read())
        return selected_items

    # Reuse any CRC-verified bytes from a previously started Hugging Face partial zip
    partial_files = sorted(
        (raw_dir / ".cache" / "huggingface" / "download").glob("*.incomplete"),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    remaining = []
    if partial_files and partial_files[0].stat().st_size > 1024 * 1024:
        p_size = partial_files[0].stat().st_size
        with partial_files[0].open("rb") as pf:
            for iid in selected_items:
                target = images_out_dir / f"{iid}.jpg"
                if target.exists():
                    continue
                entry = zip_lookup[iid]
                span = entry["comp_sz"] + 256
                if entry["offset"] + span <= p_size:
                    pf.seek(entry["offset"])
                    payload = _decode_zip_entry_bytes(pf.read(span), entry)
                    if payload is not None:
                        target.write_bytes(payload)
                        continue
                remaining.append(iid)
    else:
        remaining = [iid for iid in selected_items if not (images_out_dir / f"{iid}.jpg").exists()]

    if remaining:
        from requests.adapters import HTTPAdapter

        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        session.mount("https://", adapter)

        # Resolve CDN location once so parallel Range requests reuse keep-alive TLS sockets
        probe = session.get(zip_url, headers={"Range": "bytes=0-15"}, timeout=20, allow_redirects=True)
        direct_url = probe.url

        def _fetch_one(iid: str) -> str | None:
            entry = zip_lookup[iid]
            start = entry["offset"]
            end = start + entry["comp_sz"] + 256
            target = images_out_dir / f"{iid}.jpg"
            for attempt in range(3):
                try:
                    resp = session.get(
                        direct_url,
                        headers={"Range": f"bytes={start}-{end}"},
                        timeout=25,
                    )
                    if resp.status_code in (200, 206):
                        payload = _decode_zip_entry_bytes(resp.content, entry)
                        if payload is not None:
                            target.write_bytes(payload)
                            return iid
                except requests.RequestException:
                    time.sleep(0.5 * (attempt + 1))
            return None

        print(f"[Polyvore] Fetching {len(remaining)} remaining subset images via HTTP Range...")
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(_fetch_one, iid) for iid in remaining]
            done_cnt = 0
            for fut in as_completed(futures):
                fut.result()
                done_cnt += 1
                if done_cnt % 1000 == 0:
                    print(f"  ...fetched {done_cnt}/{len(remaining)} images")

    # Keep only items whose image actually exists on disk
    verified = {
        iid: meta
        for iid, meta in selected_items.items()
        if (images_out_dir / f"{iid}.jpg").exists()
    }
    return verified


def download_polyvore_subset(
    raw_dir: Path = RAW_POLYVORE_DIR,
    subset_dir: Path = POLYVORE_SUBSET_DIR,
    subset_size: int = POLYVORE_SUBSET_SIZE,
    seed: int = RANDOM_SEED,
) -> dict:
    """Download Polyvore metadata via snapshot_download and materialize the item subset."""
    items_json = subset_dir / "subset_items.json"
    outfits_json = subset_dir / "subset_outfits.json"
    images_dir = subset_dir / "images"

    if items_json.exists() and outfits_json.exists() and images_dir.exists():
        with items_json.open("r", encoding="utf-8") as handle:
            items = json.load(handle)
        with outfits_json.open("r", encoding="utf-8") as handle:
            outfits = json.load(handle)
        if len(items) >= min(subset_size, 5000):
            return {
                "status": "cached",
                "items": len(items),
                "outfits": len(outfits),
                "path": str(subset_dir),
            }

    _snapshot_polyvore_metadata(raw_dir)

    from huggingface_hub import hf_hub_url

    zip_url = hf_hub_url(POLYVORE_REPO_ID, "images.zip", repo_type="dataset")
    full_zip = raw_dir / "images.zip"

    if full_zip.exists():
        with zipfile.ZipFile(full_zip, "r") as archive:
            zip_lookup = {}
            for info in archive.infolist():
                lower = info.filename.lower()
                if lower.endswith((".jpg", ".jpeg", ".png")) and "/." not in lower:
                    zip_lookup[Path(info.filename).stem] = {
                        "name": info.filename,
                        "method": info.compress_type,
                        "crc": info.CRC,
                        "comp_sz": info.compress_size,
                        "offset": info.header_offset,
                    }
    else:
        cd_bytes = _ensure_zip_central_directory(raw_dir, zip_url)
        zip_lookup = _parse_zip_central_directory(cd_bytes)

    selected_items, selected_outfits = _select_polyvore_subset(
        raw_dir, set(zip_lookup.keys()), subset_size, seed
    )
    verified_items = _materialize_images_from_local_or_range(
        raw_dir, subset_dir, selected_items, zip_lookup, zip_url
    )
    verified_outfits = [
        {
            "set_id": o["set_id"],
            "split": o["split"],
            "item_ids": [iid for iid in o["item_ids"] if iid in verified_items],
        }
        for o in selected_outfits
    ]
    verified_outfits = [o for o in verified_outfits if len(o["item_ids"]) >= 2]

    subset_dir.mkdir(parents=True, exist_ok=True)
    with items_json.open("w", encoding="utf-8") as handle:
        json.dump(verified_items, handle, indent=2)
    with outfits_json.open("w", encoding="utf-8") as handle:
        json.dump(verified_outfits, handle, indent=2)

    return {
        "status": "built",
        "items": len(verified_items),
        "outfits": len(verified_outfits),
        "path": str(subset_dir),
    }


def check_deepfashion(deepfashion_dir: Path = DEEPFASHION_DIR) -> dict:
    """Check optional DeepFashion directory and print manual steps if absent."""
    if not deepfashion_dir.exists():
        return {
            "status": "skipped",
            "images": 0,
            "message": (
                f"Optional DeepFashion folder not found at {deepfashion_dir}. "
                "To enable tag sanity-checks later, manually download the DeepFashion "
                "Category & Attribute Prediction zip and extract it into data/deepfashion/."
            ),
        }

    image_files = [
        p
        for p in deepfashion_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not image_files:
        return {
            "status": "empty",
            "images": 0,
            "message": (
                f"Folder {deepfashion_dir} exists but contains no images yet. "
                "Extract the DeepFashion Category & Attribute Prediction images there if desired."
            ),
        }

    return {
        "status": "ready",
        "images": len(image_files),
        "path": str(deepfashion_dir),
    }


def validate_all() -> dict:
    """Run dataset download/validation and print a clean summary."""
    ensure_directories()
    summary = {}

    print("=== Stage 1: Dataset Setup & Validation ===")
    summary["fashion_mnist"] = download_fashion_mnist()
    print(
        f"[1/3] Fashion-MNIST ({summary['fashion_mnist']['status']}): "
        f"train={summary['fashion_mnist']['train_count']}, "
        f"test={summary['fashion_mnist']['test_count']} -> {summary['fashion_mnist']['path']}"
    )

    try:
        summary["polyvore"] = download_polyvore_subset()
        print(
            f"[2/3] Polyvore Subset ({summary['polyvore']['status']}): "
            f"items={summary['polyvore']['items']}, "
            f"outfits={summary['polyvore']['outfits']} -> {summary['polyvore']['path']}"
        )
    except Exception as exc:
        summary["polyvore"] = {"status": "error", "error": str(exc)}
        print(f"[2/3] Polyvore Subset FAILED: {exc}")

    summary["deepfashion"] = check_deepfashion()
    if summary["deepfashion"]["status"] == "ready":
        print(
            f"[3/3] DeepFashion (ready): {summary['deepfashion']['images']} images "
            f"in {summary['deepfashion']['path']}"
        )
    else:
        print(f"[3/3] DeepFashion ({summary['deepfashion']['status']}): {summary['deepfashion']['message']}")

    return summary


if __name__ == "__main__":
    validate_all()
