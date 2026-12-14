"""Stage the DISRPT test splits with the original gold files used for scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


GUM_MASKED = {"GUM_reddit_escape", "GUM_reddit_monsters"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--disrpt-data", type=Path, required=True)
    cli.add_argument("--rstdt-test", type=Path, required=True)
    cli.add_argument("--gum-rstweb", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    manifest = {}
    splits = args.output / "split"
    splits.mkdir(parents=True, exist_ok=True)
    for corpus, expected in (("eng.rst.rstdt", 38), ("eng.erst.gum", 32), ("nld.rst.nldt", 12)):
        split = args.disrpt_data / corpus / f"{corpus}_test.conllu"
        conllu = split.read_text(encoding="utf-8")
        order = [line.split(" = ", 1)[1] for line in conllu.splitlines() if line.startswith("# newdoc id = ")]
        if len(set(order)) != len(order) or len(order) != expected:
            raise ValueError(f"Expected {expected} unique test documents for {corpus}")
        excluded = GUM_MASKED if corpus == "eng.erst.gum" else set()
        kept = sorted(set(order) - excluded)
        record = {"test_ids": kept, "excluded_ids": sorted(excluded), "split_sha256": sha256(split), "gold_sha256": {}}
        manifest[corpus] = record
        shutil.copyfile(split, splits / split.name)
        if corpus == "nld.rst.nldt":
            continue
        rstdt = corpus == "eng.rst.rstdt"
        gold = args.output / "data/rs3" / corpus / ("ldc-test" if rstdt else "test")
        gold.mkdir(parents=True, exist_ok=True)
        for doc in kept:
            names = (f"{doc}.out.dis", f"{doc}.out.edus") if rstdt else (f"{doc}.rs4",)
            for name in names:
                path = (args.rstdt_test if rstdt else args.gum_rstweb) / name
                shutil.copyfile(path, gold / name)
                record["gold_sha256"][name] = sha256(path)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
