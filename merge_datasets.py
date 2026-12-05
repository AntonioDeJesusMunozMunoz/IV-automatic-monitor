from pathlib import Path
import shutil
import yaml

SOURCES = [Path("data/proyIA_8020_3"), Path("data/proyIA_ver1-8020_2")]
OUT = Path("proyIA_8020_3X2")
DEDUPE = True  # skip images from later datasets whose source image is already in an earlier one

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}


def source_key(img: Path) -> str:
    # Roboflow names look like "164935_jpg.rf.<hash>.jpg"; the part before ".rf." is the original image
    return img.name.split(".rf.")[0]


# check that class names match across datasets
names = None
for src in SOURCES:
    with open(src / "data.yaml", encoding="utf-8") as f:
        n = yaml.safe_load(f)["names"]
    if names is None:
        names = n
    elif n != names:
        raise SystemExit(f"Class names differ in {src}: {n} vs {names}")

counts = {}
seen_prev = set()

for i, src in enumerate(SOURCES, start=1):
    seen_here = set()
    for folder in src.iterdir():
        split = SPLIT_NAMES.get(folder.name)
        if split is None or not (folder / "images").is_dir():
            continue

        img_out = OUT / split / "images"
        lbl_out = OUT / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img in (folder / "images").iterdir():
            if img.suffix.lower() not in IMG_EXTS:
                continue
            key = source_key(img)
            if DEDUPE and key in seen_prev:
                counts[("skipped", split)] = counts.get(("skipped", split), 0) + 1
                continue
            seen_here.add(key)

            new_name = f"d{i}_{img.name}"
            shutil.copy2(img, img_out / new_name)

            lbl = folder / "labels" / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, lbl_out / f"d{i}_{img.stem}.txt")

            counts[("copied", split)] = counts.get(("copied", split), 0) + 1
    seen_prev |= seen_here

data = {
    "path": str(OUT.resolve()),
    "train": "train/images",
    "val": "valid/images",
    "nc": len(names),
    "names": names,
}
if (OUT / "test" / "images").is_dir():
    data["test"] = "test/images"

with open(OUT / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

for (kind, split), n in sorted(counts.items()):
    print(f"{kind:8s} {split:6s} {n}")
print(f"\nDone: {OUT / 'data.yaml'}")