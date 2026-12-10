#!/usr/bin/env python3
"""Download YOLOv8n weights and the 30-frame eval / replay image set.

Images are Wikimedia Commons stills (not used to train or fine-tune the detector).
"""

from __future__ import annotations

import json
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ros2_perception_target.paths import CACHE_DIR  # noqa: E402

USER_AGENT = "ros2-perception-target/0.1 (https://github.com/Ailmhan/ros2-perception-target)"
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"

# 15 cup / 15 not-cup. File titles on Commons; thumbs are 640px wide.
POSITIVES = [
    "Coffee_mug.jpg",
    "Mug_of_Coffee.JPG",
    "A_small_cup_of_coffee.JPG",
    "Cup_of_coffee_2.jpg",
    "White_coffee_cup.jpg",
    "Coffee_Cup_and_Saucer.jpg",
    "A_cup_of_coffee_on_a_saucer.jpg",
    "Cappuccino.jpg",
    "Espresso_Coffee.jpg",
    "Tea_cup_icon.png",
    "Porcelain_cup.jpg",
    "Red_cup.jpg",
    "Empty_coffee_cup.jpg",
    "Mug.jpg",
    "Black_coffee_in_white_cup.jpg",
]

NEGATIVES = [
    "Office_chair.jpg",
    "Laptop_computer.jpg",
    "Bicycle.jpg",
    "Wooden_table.jpg",
    "Computer_keyboard.jpg",
    "Computer_mouse.jpg",
    "Book_stack.jpg",
    "Empty_room.jpg",
    "Park_bench.jpg",
    "Spoon.jpg",
    "Fork.jpg",
    "Plate.jpg",
    "Backpack.jpg",
    "Umbrella.jpg",
    "Wristwatch.jpg",
]


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"exists {dest}")
        return
    print(f"get {url} -> {dest}")
    with urllib.request.urlopen(_request(url), timeout=60) as resp:
        dest.write_bytes(resp.read())


def commons_thumb(filename: str, width: int = 640) -> str | None:
    api = (
        "https://commons.wikimedia.org/w/api.php?action=query"
        f"&titles=File:{urllib.parse.quote(filename)}"
        "&prop=imageinfo&iiprop=url&iiurlwidth="
        f"{width}&format=json"
    )
    with urllib.request.urlopen(_request(api), timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if infos:
            return infos[0].get("thumburl") or infos[0].get("url")
    return None


def commons_search(query: str, limit: int) -> list[tuple[str, str]]:
    api = (
        "https://commons.wikimedia.org/w/api.php?action=query"
        "&generator=search&gsrnamespace=6"
        f"&gsrsearch={urllib.parse.quote(query)}"
        f"&gsrlimit={limit}&prop=imageinfo&iiprop=url&iiurlwidth=640&format=json"
    )
    with urllib.request.urlopen(_request(api), timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    out: list[tuple[str, str]] = []
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        title = page.get("title", "").replace("File:", "")
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        url = infos[0].get("thumburl") or infos[0].get("url")
        if url:
            out.append((title, url))
    return out


def fetch_labeled_set(n_pos: int = 15, n_neg: int = 15) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()

    def add(title: str, url: str, has_cup: bool) -> None:
        key = title.lower()
        if key in seen:
            return
        seen.add(key)
        rows.append({"file": _safe_name(title, len(rows)), "source_title": title, "url": url, "has_cup": has_cup})

    for title in POSITIVES:
        if sum(r["has_cup"] for r in rows) >= n_pos:
            break
        url = commons_thumb(title)
        if url:
            add(title, url, True)

    for query in ("coffee mug", "ceramic cup", "teacup", "espresso cup"):
        if sum(r["has_cup"] for r in rows) >= n_pos:
            break
        for title, url in commons_search(query, 20):
            if sum(r["has_cup"] for r in rows) >= n_pos:
                break
            if title.lower().endswith((".svg", ".tif", ".tiff", ".webm", ".ogv")):
                continue
            add(title, url, True)

    for title in NEGATIVES:
        if sum(not r["has_cup"] for r in rows) >= n_neg:
            break
        url = commons_thumb(title)
        if url:
            add(title, url, False)

    for query in ("office chair", "laptop computer", "bicycle side", "empty wooden table", "computer keyboard"):
        if sum(not r["has_cup"] for r in rows) >= n_neg:
            break
        for title, url in commons_search(query, 20):
            if sum(not r["has_cup"] for r in rows) >= n_neg:
                break
            if title.lower().endswith((".svg", ".tif", ".tiff", ".webm", ".ogv")):
                continue
            add(title, url, False)

    return rows[: n_pos + n_neg]


def _safe_name(title: str, index: int) -> str:
    stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in title)
    stem = stem[:80] or "image"
    return f"{index:02d}_{stem}"


def main() -> None:
    model_src = ROOT / "models" / "yolov8n.pt"
    download(YOLO_URL, model_src)
    cache_model = CACHE_DIR / "yolov8n.pt"
    cache_model.parent.mkdir(parents=True, exist_ok=True)
    if not cache_model.exists() or cache_model.stat().st_size != model_src.stat().st_size:
        shutil.copy2(model_src, cache_model)
        print(f"cached {cache_model}")

    labels_path = ROOT / "data" / "eval" / "labels.json"
    if labels_path.is_file():
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        print(f"using existing labels {labels_path}")
    else:
        print("searching Wikimedia Commons for 30 eval frames...")
        labels = fetch_labeled_set()
        labels_path.parent.mkdir(parents=True, exist_ok=True)

    eval_dir = ROOT / "data" / "eval" / "images"
    sample_dir = ROOT / "data" / "samples"
    eval_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    kept: list[dict] = []
    for row in labels:
        dest = eval_dir / row["file"]
        if not dest.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
            dest = dest.with_suffix(".jpg")
            row["file"] = dest.name
        try:
            download(row["url"], dest)
        except Exception as exc:  # noqa: BLE001 — keep going on a single bad file
            print(f"skip {row.get('source_title')}: {exc}")
            continue
        if dest.stat().st_size < 2000:
            print(f"skip tiny {dest}")
            dest.unlink(missing_ok=True)
            continue
        kept.append(row)

    labels_path.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {labels_path} ({len(kept)} frames)")

    # Replay folder: cup frames only, so RViz has a target most of the time.
    cups = [r for r in kept if r["has_cup"]]
    for row in cups[:8]:
        src = eval_dir / row["file"]
        dst = sample_dir / row["file"]
        if src.is_file():
            shutil.copy2(src, dst)
    cache_samples = CACHE_DIR / "samples"
    if cache_samples.exists():
        shutil.rmtree(cache_samples)
    shutil.copytree(sample_dir, cache_samples)
    cache_eval = CACHE_DIR / "eval"
    if cache_eval.exists():
        shutil.rmtree(cache_eval)
    shutil.copytree(ROOT / "data" / "eval", cache_eval)
    print(f"samples {sample_dir} ({len(list(sample_dir.iterdir()))} files)")
    print("done")


if __name__ == "__main__":
    main()
