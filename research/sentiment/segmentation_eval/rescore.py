"""Reapply the official scorer to saved paired predictions."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from evaluate import conllu_gold, counts, input_data, micro


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--nldt-gold", type=Path)
    args = cli.parse_args()
    rows = [json.loads(line) for line in (args.run / "predictions.jsonl").read_text().splitlines()]
    report = json.loads((args.run / "report.json").read_text())
    if args.nldt_gold:
        from isanlp_rst.universal_parser.predictor import PredictorUniRST
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-large", use_fast=True)
        tokenizer.add_tokens(["<P>"])
        predictor = SimpleNamespace(tokenizer=tokenizer, label_maps=None, relinventory_idx=0,
                                    _recount_spans=PredictorUniRST._recount_spans)
        predictor.tokenize = PredictorUniRST.tokenize.__get__(predictor)
        gold = {name: (words, breaks) for name, words, breaks, _ in conllu_gold(args.nldt_gold)}
        assert sum(len(breaks) for _, breaks in gold.values()) == 338
        for row in rows:
            words, breaks = gold[row["id"]]
            tokenized = input_data(predictor, words, breaks)
            assert len(tokenized.input_sentences[0]) == row["subwords"]
            row["gold_breaks"] = tokenized.edu_breaks[0]
    for arm in ("native", "pcc"):
        for row in rows:
            row[arm + "_counts"] = counts(row[arm + "_tree"], row[arm + "_breaks"],
                                           row["gold_tree"], row["gold_breaks"])
        report[arm] = micro([row[arm + "_counts"] for row in rows])
    report["delta"] = {key: report["pcc"][key] - value for key, value in report["native"].items()}
    (args.run / "report-rescored.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
