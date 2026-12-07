from pathlib import Path
import shutil

root = Path("data/fotos_camara_goteo")
fixed_files = 0
fixed_rows = 0

for label_dir in root.glob("*/labels"):
    backup = label_dir.parent / "labels_orig"
    if not backup.exists():
        shutil.copytree(label_dir, backup)  # backup once, never overwritten

    for txt in label_dir.glob("*.txt"):
        out, changed = [], False
        for line in txt.read_text().splitlines():
            p = line.split()
            if len(p) == 5:  # class cx cy w h  ->  polygon
                c = p[0]
                cx, cy, w, h = map(float, p[1:])
                x1, y1, x2, y2 = cx - w/2, cy - h/2, cx + w/2, cy + h/2
                out.append(f"{c} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}")
                changed = True
                fixed_rows += 1
            elif p:
                out.append(line)
        if changed:
            txt.write_text("\n".join(out) + "\n")
            fixed_files += 1

    cache = label_dir.with_suffix(".cache")  # labels.cache sits next to the labels folder
    if cache.exists():
        cache.unlink()

print(f"fixed {fixed_rows} box rows in {fixed_files} files")