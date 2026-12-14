"""Validate RuleCD annotations, file paths, and image/mask encoding."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ("t1_image", "t2_image", "rule_mask", "gt_mask", "reference_mask")


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main():
    checked = set()
    report = {}
    expected = {"HRSCD": (4804, 488, 1208, 6500), "Hi-UCD": (2762, 300, 1889, 2593)}
    for ds, (ntrain, nval, ntest, nbalanced) in expected.items():
        folder = ROOT / "benchmark/manifests" / ds
        base = read(folder / "benchmark.jsonl")
        main_rows = read(folder / "main_train_with_eval.jsonl")
        assert len({r["id"] for r in base}) == len(base)
        assert len({r["id"] for r in main_rows}) == len(main_rows)
        assert Counter(r["split"] for r in base) == {"train": ntrain, "val": nval, "test": ntest}
        assert Counter(r["split"] for r in main_rows) == {
            "train": nbalanced,
            "val": nval,
            "test": ntest,
        }
        for split in ("train", "val", "test"):
            assert read(folder / f"{split}.jsonl") == [r for r in base if r["split"] == split]
        for split in ("val", "test"):
            assert {r["id"]: r for r in base if r["split"] == split} == {
                r["id"]: r for r in main_rows if r["split"] == split
            }
        sources = {
            s: {r["source_id"] for r in base if r["split"] == s} for s in ("train", "val", "test")
        }
        assert not (
            sources["train"] & sources["val"]
            or sources["train"] & sources["test"]
            or sources["val"] & sources["test"]
        )
        for row in base + main_rows:
            assert row["instruction"].strip()
            for key in PATH_KEYS:
                rel = Path(row[key])
                p = ROOT / rel
                assert (
                    not rel.is_absolute()
                    and p.resolve().is_relative_to(ROOT)
                    and not p.is_symlink()
                ), p
                assert p.is_file(), p
                if p in checked:
                    continue
                arr = np.array(Image.open(p))
                assert arr.shape[:2] == (512, 512), (p, arr.shape)
                if key not in ("t1_image", "t2_image"):
                    assert np.logical_or(arr == 0, arr == 255).all(), p
                    if key == "gt_mask" and row["id"].startswith("neg"):
                        assert not arr.any(), p
                checked.add(p)
        report[ds] = {"benchmark": len(base), "main_train": nbalanced, "val": nval, "test": ntest}
    print(json.dumps({"datasets": report, "assets_checked": len(checked)}, indent=2))


if __name__ == "__main__":
    main()
