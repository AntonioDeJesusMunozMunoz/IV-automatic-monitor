from pathlib import Path
import shutil
import yaml

SOURCES = [Path("data/proyIA_fotos_tecX3X2"), Path("data/fotos_camara_goteo")]
OUT = Path("proyIA_fotos_tecX3X2XCamara")
DEDUPE = True  # skip images from later datasets whose source image is already in an earlier one

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}


def source_key(img: Path) -> str:
    # Roboflow names look like "164935_jpg.rf.<hash>.jpg"; the part before ".rf." is the original image
    return img.name.split(".rf.")[0]


def load_names(src: Path) -> list:
    with open(src / "data.yaml", encoding="utf-8") as f:
        n = yaml.safe_load(f)["names"]
    if isinstance(n, dict):
        return [n[k] for k in sorted(n)]
    return list(n)


def remap_label(src_lbl: Path, dst_lbl: Path, mapping: dict):
    # Only the first token (class id) changes, so this works for boxes and polygons
    out = []
    for line in src_lbl.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        parts[0] = str(mapping[int(parts[0])])
        out.append(" ".join(parts))
    dst_lbl.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")


# build a unified class list (by name) and a per-dataset id mapping
all_names = []
id_maps = []
for src in SOURCES:
    names = load_names(src)
    for nm in names:
        if nm not in all_names:
            all_names.append(nm)
    id_maps.append({i: all_names.index(nm) for i, nm in enumerate(names)})
    print(f"{src.name}: {id_maps[-1]}")

print(f"Unified classes: {dict(enumerate(all_names))}\n")

counts = {}
seen_prev = set()

for i, (src, mapping) in enumerate(zip(SOURCES, id_maps), start=1):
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

            shutil.copy2(img, img_out / f"d{i}_{img.name}")

            lbl = folder / "labels" / f"{img.stem}.txt"
            if lbl.exists():
                remap_label(lbl, lbl_out / f"d{i}_{img.stem}.txt", mapping)

            counts[("copied", split)] = counts.get(("copied", split), 0) + 1
    seen_prev |= seen_here

data = {
    "path": str(OUT.resolve()),
    "train": "train/images",
    "val": "valid/images",
    "nc": len(all_names),
    "names": dict(enumerate(all_names)),
}
if (OUT / "test" / "images").is_dir():
    data["test"] = "test/images"

with open(OUT / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

for (kind, split), n in sorted(counts.items()):
    print(f"{kind:8s} {split:6s} {n}")
print(f"\nDone: {OUT / 'data.yaml'}")