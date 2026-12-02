"""Check that the downloaded Amazon Reviews '23 archives equal the pinned Hugging Face release.

The cohorts were built from the McAuley Lab server's gzip files
(raw/review_categories/<category>.jsonl.gz). The same files are published,
uncompressed, in the Hugging Face dataset McAuley-Lab/Amazon-Reviews-2023.
This script decompresses each local archive and compares its SHA-256 and size
with the Hugging Face LFS object at a fixed revision, recorded below.
Prints a JSON report; exits non-zero on any mismatch.

    python3 -B research/sentiment/replication/verify_amazon_source.py --run-dir RUN_DIR
"""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

HF_DATASET = "McAuley-Lab/Amazon-Reviews-2023"
HF_REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"
# LFS SHA-256 and byte size of raw/review_categories/<category>.jsonl at HF_REVISION.
HF_FILES = {
    "All_Beauty": ("36ca7c48440a8247b2dca0174d095238422b506a8a80c114dca722b7715f1c94", 326611506),
    "Appliances": ("d9dd03aa9be0c8e6fea66d8ce99a7e5b359e272d6323186c1aa80f6d36af1dab", 929451412),
    "Musical_Instruments": ("63aee24d5b9eaf0069cf638703e2d62eb80fde5d2c00ca3d29881d645f6214b3", 1557845107),
    "Software": ("dc119f99c466a39a09e2513c9e48eb5821fb42b1459f3026bcf71b08e6770741", 1869151448),
}


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--run-dir", required=True, type=Path, help="Folder with the four <category>.jsonl.gz files")
    args = cli.parse_args()
    report, ok = {"hf_dataset": HF_DATASET, "hf_revision": HF_REVISION, "files": {}}, True
    for category, (expected, size) in HF_FILES.items():
        digest, length = sha256(), 0
        with gzip.open(args.run_dir / f"{category}.jsonl.gz", "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
                length += len(block)
        match = digest.hexdigest() == expected and length == size
        ok &= match
        report["files"][category] = {"decompressed_sha256": digest.hexdigest(), "bytes": length,
                                     "matches_hf_revision": match}
    report["all_match"] = ok
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
