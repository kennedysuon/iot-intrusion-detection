"""
Step 1: read CIC-IoT2023 train/validation/test CSVs, map raw labels to 6 classes,
take a per-class capped random sample of each split, clean, and save.

The CSVs are large, so they're read in chunks; memory stays small.

Run:  python load_data.py
Output: data/train_sample.csv, data/validation_sample.csv, data/test_sample.csv

"""
import os
import numpy as np
import pandas as pd

DATA_DIR = r"C:\Users\15622\Desktop\CICIOT23"   # folder with train/ validation/ test/
OUT_DIR = "data"

# Max rows kept per class in each split (rare classes keep everything they have)
CAPS = {"train": 30_000, "validation": 10_000, "test": 10_000}
CHUNK = 500_000
SEED = 42


def map_label(raw):
    """Raw CIC-IoT2023 label -> one of 6 classes. Spoofing (and unknowns) -> None."""
    r = str(raw).strip().lower()
    if r.startswith("benign"):
        return "Benign"
    if r.startswith("ddos") or r.startswith("dos"):
        return "DoS/DDoS"
    if r.startswith("recon") or r.startswith("vulnerabilityscan"):
        return "Recon"
    if r.startswith("dictionarybruteforce"):
        return "BruteForce"
    if r.startswith(("sqlinjection", "xss", "commandinjection",
                     "browserhijacking", "backdoor_malware", "uploading_attack")):
        return "Web"
    if r.startswith("mirai"):
        return "Mirai"
    return None


def find_label_col(path):
    cols = pd.read_csv(path, nrows=0).columns
    for c in cols:
        if c.strip().lower() == "label":
            return c
    raise KeyError(f"No 'label' column in {path}. Columns: {list(cols)}")


def sample_split(split):
    path = os.path.join(DATA_DIR, split, f"{split}.csv")
    label_col = find_label_col(path)
    cap = CAPS[split]
    rng = np.random.default_rng(SEED)

    kept = None
    raw_counts = {}
    print(f"\n=== {split}: reading {path}")
    for i, chunk in enumerate(pd.read_csv(path, chunksize=CHUNK)):
        for k, v in chunk[label_col].value_counts().items():
            raw_counts[k] = raw_counts.get(k, 0) + v

        chunk["cls"] = chunk[label_col].map(map_label)
        chunk = chunk.dropna(subset=["cls"])
        # Bottom-k sampling: random key per row, keep the cap smallest keys per class.
        # Gives a uniform random sample per class without loading the whole file.
        chunk["_r"] = rng.random(len(chunk))
        kept = chunk if kept is None else pd.concat([kept, chunk])
        kept = kept.sort_values("_r").groupby("cls", group_keys=False).head(cap)
        print(f"  chunk {i + 1} done", end="\r")

    print("\nRaw label counts (full file):")
    for k, v in sorted(raw_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:30s} {v:>10,}  -> {map_label(k)}")

    kept = kept.drop(columns=["_r", label_col])
    kept = kept.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()

    print(f"\n{split} sample class counts:")
    print(kept["cls"].value_counts().to_string())

    out = os.path.join(OUT_DIR, f"{split}_sample.csv")
    kept.to_csv(out, index=False)
    print(f"Saved {len(kept):,} rows to {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for split in ["train", "validation", "test"]:
        sample_split(split)


if __name__ == "__main__":
    main()