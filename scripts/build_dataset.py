"""Merge 3 shrimp datasets into one single-class YOLO detection dataset.

Run from the repo root:  python scripts/build_dataset.py <path to Dataset dir>
Output: data/{train,val,test}/{images,labels}, data/data.yaml
"""
import json
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("..")
out = Path(__file__).resolve().parent.parent / "data"
for s in ("train", "val", "test"):
    (out / s / "images").mkdir(parents=True, exist_ok=True)
    (out / s / "labels").mkdir(parents=True, exist_ok=True)

counts = {}


def add(split, name, img_path, lines):
    (out / split / "images" / (name + ".jpg")).write_bytes(Path(img_path).read_bytes())
    (out / split / "labels" / (name + ".txt")).write_text("\n".join(lines))
    counts[split] = counts.get(split, 0) + 1


# 1) Roboflow YOLO datasets -> force every class id to 0 ("shrimp")
for folder, tag in (("shrimp datasets.v5i.yolo26", "rfv5"), ("Shrimp Detection.v2i.yolo26", "rfdet")):
    for rf_split, split in (("train", "train"), ("valid", "val"), ("test", "test")):
        d = src / folder / rf_split
        if not d.exists():
            continue
        for img in (d / "images").glob("*.jpg"):
            lbl = d / "labels" / (img.stem + ".txt")
            lines = []
            if lbl.exists():
                for ln in lbl.read_text().splitlines():
                    p = ln.split()
                    if len(p) >= 5:
                        lines.append("0 " + " ".join(p[1:]))
            add(split, f"{tag}_{img.stem}", img, lines)

# 2) COCO black tiger prawn (fold 1): train -> train/val (90/10), test -> test
root = src / "black_tiger_prawn_coco_instance_dataset"
for js, split in (("train", "train"), ("test", "test")):
    d = json.loads((root / "annotations" / "1fold" / f"{js}.json").read_text())
    by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    for i, im in enumerate(d["images"]):
        w, h = im["width"], im["height"]
        lines = []
        for a in by.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            lines.append(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        sp = "val" if (split == "train" and i % 10 == 0) else split
        add(sp, "bt_" + Path(im["file_name"]).stem, root / "images" / im["file_name"], lines)

(out / "data.yaml").write_text(
    "path: data\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 1\nnames: ['shrimp']\n"
)
print(counts)
