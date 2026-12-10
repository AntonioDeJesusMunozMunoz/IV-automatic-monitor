from pathlib import Path
import random
import re
import shutil
import tkinter as tk
from tkinter import filedialog
import yaml

VAL_FRAC = 0.20
TEST_FRAC = 0.0   # set e.g. 0.10 if you want a test split too
SEED = 67

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def elegirYaml():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return filedialog.askopenfilename(
            title="elegir data.yaml",
            filetypes=[("yaml", "*.yaml *.yml")],
            initialdir=".",
        )
    finally:
        root.destroy()


def group_key(name: str) -> str:
    # same original photo -> same key (strips the Roboflow ".rf.<hash>" part and the d1_/d2_ prefix)
    k = name.split(".rf.")[0]
    return re.sub(r"^d\d+_", "", k)


yaml_path = elegirYaml()
if not yaml_path:
    raise SystemExit("No yaml selected")

SRC = Path(yaml_path).parent
OUT = SRC.parent / f"{SRC.name}_split"

# pool every image from every split, grouped by original photo
groups = {}
for split in ("train", "valid", "val", "test"):
    imgs = SRC / split / "images"
    if not imgs.is_dir():
        continue
    for img in imgs.iterdir():
        if img.suffix.lower() in IMG_EXTS:
            lbl = SRC / split / "labels" / f"{img.stem}.txt"
            groups.setdefault(group_key(img.name), []).append((img, lbl))

total = sum(len(v) for v in groups.values())
if total == 0:
    raise SystemExit(f"No images found under {SRC}")

keys = sorted(groups)
random.Random(SEED).shuffle(keys)

assign = {"train": [], "valid": [], "test": []}
n_val = n_test = 0
for k in keys:
    if n_val < VAL_FRAC * total:
        assign["valid"].append(k)
        n_val += len(groups[k])
    elif n_test < TEST_FRAC * total:
        assign["test"].append(k)
        n_test += len(groups[k])
    else:
        assign["train"].append(k)

if OUT.exists():
    shutil.rmtree(OUT)

for split, ks in assign.items():
    if not ks:
        continue
    (OUT / split / "images").mkdir(parents=True)
    (OUT / split / "labels").mkdir(parents=True)
    n = 0
    for k in ks:
        for img, lbl in groups[k]:
            shutil.copy2(img, OUT / split / "images" / img.name)
            if lbl.exists():
                shutil.copy2(lbl, OUT / split / "labels" / lbl.name)
            n += 1
    print(f"{split:6s} {n} images ({n / total:.1%})")

with open(yaml_path, encoding="utf-8") as f:
    src_yaml = yaml.safe_load(f)

data = {"train": "train/images", "val": "valid/images",
        "nc": src_yaml["nc"], "names": src_yaml["names"]}
if assign["test"]:
    data["test"] = "test/images"

with open(OUT / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

print(f"\nDone: {OUT / 'data.yaml'}")