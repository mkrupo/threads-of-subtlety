"""Paired native vs PCC segmentation on identical UniRST word/subword inputs."""
import argparse
from collections import Counter
import json
from itertools import islice
from pathlib import Path
import re
import shutil
import tempfile

import torch

# Import the paper's corpus reader and scorer before the released inference
# wrapper registers backward-compatibility aliases for these module names.
from src.universal_parser.data_manager import DataManager
from src.universal_parser.src.corpus.data import DisDocument
from src.universal_parser.src.corpus.utils_dis_thiago import readEduDoc
from src.universal_parser.src.parser.metrics import get_batch_metrics, get_micro_metrics
from isanlp_rst.parser import Parser
from isanlp_rst.universal_parser.src.parser.data import Data

PCC = "deu.rst.pcc"
ENTROPY_FIELD = re.compile(r";entropy=[^:]+")


def default_gold(corpus, source, fine):
    if fine:
        from isanlp_rst.universal_parser.data_manager import DataManager as FineDataManager
        name = {"eng.rst.rstdt": "RST-DT", "eng.erst.gum": "GUM"}[corpus]
        manager = FineDataManager(name, relation_granularity="fine", data_root="data")
    else:
        manager = DataManager(corpus)
    for path in source:
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            if path.suffix == ".dis":
                original_edus = path.with_suffix(".edus")
                dis = DisDocument(str(path), str(original_edus))
                # The upstream reader leaves its EDU initialization commented out.
                readEduDoc(str(original_edus), dis)
                dis.read()
                if fine:
                    for node in dis.tree.subtrees(lambda node: node.label() != "EDU"):
                        roles, relation = node.label().split("-", 1)
                        relation = re.sub(r"(?:-[nse])+$", "", relation.lower())
                        if relation == "textualorganization":
                            relation = "textual-organization"
                        if roles == "NN" and not relation.endswith("-mn"):
                            relation += "-mn"
                        node.set_label(f"{roles}-{relation}")
                dis.writeTree(temp, ".lisp")
                (temp / original_edus.name).write_text("\n".join(
                    " ".join(dis.tokendict[token] for token in dis.edudict[edu])
                    for edu in dis.eduIds
                ) + "\n")
            elif fine:
                # The fine-tuning fork reads XML but uses the .rs3 suffix to
                # name its outputs. Retain the RS4 contents byte-for-byte.
                source_dir = temp / "source"
                source_dir.mkdir()
                source_file = source_dir / path.with_suffix(".rs3").name
                shutil.copyfile(path, source_file)
                manager.convert_doc(source_file.name, str(source_dir), temp)
            else:
                manager.convert_doc(path.name, str(path.parent), temp)
            edu_file = next(temp.glob("*.edus"))
            tree_file = next(temp.glob("*.lisp"))
            doc = manager.generate_input(tree_file, edu_file, edu_file)
        if doc.sentences and doc.edu_breaks[-1] == len(doc.sentences) - 1:
            yield path.stem.removesuffix(".out"), doc.sentences, doc.edu_breaks, " ".join(doc.label_for_metrics_list) or "NONE"
        else:
            raise ValueError(f"Unaligned gold file {path}")


def conllu_gold(path):
    doc_id = None
    words, starts = [], []
    for line in path.read_text().splitlines() + ["# newdoc id = EOF"]:
        if line.startswith("# newdoc id = "):
            if words:
                assert starts and starts[0] == 0
                yield doc_id, words, [next_start - 1 for next_start in starts[1:]] + [len(words) - 1], None
            doc_id = line.split(" = ", 1)[1]
            words, starts = [], []
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if not cols[0].isdigit():
            continue
        if "Seg=B-seg" in cols[-1].split("|"):
            starts.append(len(words))
        words.append(cols[1])


def input_data(predictor, words, breaks):
    return predictor.tokenize(Data(
        input_sentences=[words], edu_breaks=[breaks],
        decoder_input=[[]], relation_label=[[]], parsing_breaks=[[]], golden_metric=[[]],
    ))


def decode(predictor, doc, inventory_index, forced=None):
    _, _, trees, _, predicted = predictor.model.testing_loss(
        doc.input_sentences, doc.sent_breaks, doc.entity_ids, doc.entity_position_ids,
        doc.edu_breaks if forced is None else [forced], [[]], [[]], generate_tree=True,
        use_pred_segmentation=forced is None, dataset_index=[inventory_index],
    )
    breaks = list(map(int, predicted[0])) if forced is None else forced
    assert breaks and breaks[-1] == len(doc.input_sentences[0]) - 1
    assert sorted(set(breaks)) == breaks
    return trees[0][0], breaks


def get_pcc_breaks(predictor, doc, index):
    _, _, _, predicted = predictor.model.encoder(
        doc.input_sentences, doc.entity_ids, doc.entity_position_ids, doc.edu_breaks,
        sent_breaks=doc.sent_breaks, is_test=True, dataset_index=[index],
    )
    return list(map(int, predicted[0]))


def leaf_texts(node):
    if node.left is None and node.right is None:
        return [node.text]
    return leaf_texts(node.left) + leaf_texts(node.right)


def signature(node):
    if node.left is None and node.right is None:
        return (" ".join(node.text.split()),)
    return node.relation, node.nuclearity, signature(node.left), signature(node.right)


def check_public_interface(parser, words):
    text = " ".join(words)
    try:
        default = parser(text)["rst"][0]
        replay = parser.from_edus(leaf_texts(default))["rst"][0]
        return {"same_tree": signature(default) == signature(replay)}
    except (ValueError, KeyError, IndexError, AssertionError, RuntimeError) as exc:
        return {"same_tree": False, "error": f"{type(exc).__name__}: {exc}"}


def counts(pred_tree, pred_breaks, gold_tree, gold_breaks):
    if gold_tree is None:
        return [len(gold_breaks), len(pred_breaks), len(set(gold_breaks) & set(pred_breaks))]
    pred_tree = ENTROPY_FIELD.sub("", pred_tree)
    result = get_batch_metrics([[pred_tree]], [gold_tree], [pred_breaks], [gold_breaks], use_org_parseval=True)
    return [int(v) for v in [*result[:6], *result[-1]]]


def micro(rows):
    summed = list(map(sum, zip(*rows, strict=True)))
    if len(summed) == 3:
        return {"seg": 200 * summed[2] / (summed[0] + summed[1])}
    span, relation, nuc, full, seg = get_micro_metrics(*summed)
    return {k: 100 * v for k, v in zip(
        ("seg", "span", "relation", "nuclearity", "full"), (seg[-1], span[-1], relation[-1], nuc[-1], full),
        strict=True,
    )}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", required=True, choices=["eng.rst.rstdt", "eng.erst.gum", "nld.rst.nldt"])
    cli.add_argument("--stock", type=Path, required=True)
    cli.add_argument("--fine", type=Path)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--gold-only", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir()
    torch.set_num_threads(1)
    if args.corpus == "nld.rst.nldt":
        docs = conllu_gold(Path("split", f"{args.corpus}_test.conllu"))
    else:
        split, extension = ("ldc-test", "*.dis") if args.corpus == "eng.rst.rstdt" else ("test", "*.rs4")
        files = sorted(Path("data/rs3", args.corpus, split).glob(extension))
        assert files
        docs = default_gold(args.corpus, files, bool(args.fine))
    data = list(islice(docs, args.limit)) if args.limit else list(docs)
    if args.gold_only:
        summary = [{"id": name, "words": len(words), "edus": len(breaks)} for name, words, breaks, _ in data]
        (args.output / "gold-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Validated {len(data)} gold documents.", flush=True)
        return
    stock_name = dict(model_dir=str(args.stock), hf_model_version="unirst", cuda_device=0)
    if args.fine is None:
        parser = Parser(**stock_name, relinventory=args.corpus)
        pcc = parser.predictor
    else:
        parser = Parser(relation_head_dir=str(args.fine), hf_model_version="unirst", cuda_device=0)
        pcc = Parser(**stock_name, relinventory=PCC).predictor
    predictor = parser.predictor
    inventory_index = predictor.relinventory_idx
    pcc_index = pcc.dataset_names.index(PCC)
    rows = []
    with torch.inference_mode(), (args.output/"predictions.jsonl").open("x") as stream:
        for index, (name, words, breaks, gold_tree) in enumerate(data):
            doc = input_data(predictor, words, breaks)
            gold_breaks = doc.edu_breaks[0]
            assert len(gold_breaks) == len(breaks), name
            assert gold_breaks[-1] == len(doc.input_sentences[0]) - 1, name
            pcc_doc = doc if pcc is predictor else input_data(pcc, words, breaks)
            assert pcc_doc.input_sentences == doc.input_sentences, name
            native, native_breaks = decode(predictor, doc, inventory_index)
            replay, replay_breaks = decode(predictor, doc, inventory_index, forced=native_breaks)
            assert (native, native_breaks) == (replay, replay_breaks), f"Token-aligned native replay differed: {name}"
            pcc_breaks = get_pcc_breaks(pcc, pcc_doc, pcc_index)
            pcc_tree, pcc_breaks = decode(predictor, doc, inventory_index, forced=pcc_breaks)
            row = {
                "id": name, "words": len(words), "subwords": len(doc.input_sentences[0]),
                "gold_breaks": gold_breaks, "gold_tree": gold_tree,
                "native_breaks": native_breaks, "native_tree": native,
                "pcc_breaks": pcc_breaks, "pcc_tree": pcc_tree,
                "native_counts": counts(native, native_breaks, gold_tree, gold_breaks),
                "pcc_counts": counts(pcc_tree, pcc_breaks, gold_tree, gold_breaks),
                "public_from_edus": check_public_interface(parser, words) if index < 3 else None,
            }
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(name, index + 1, len(data), row["public_from_edus"], flush=True)
    native = micro([row["native_counts"] for row in rows])
    shared = micro([row["pcc_counts"] for row in rows])
    report = {
        "corpus": args.corpus, "fine": bool(args.fine), "pilot": args.limit,
        "documents": len(rows), "exact_native_replay": len(rows),
        "native": native, "pcc": shared,
        "delta": {k: shared[k] - native[k] for k in native},
        "public_api_replay": dict(Counter(str(row["public_from_edus"]) for row in rows if row["public_from_edus"] is not None)),
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
    }
    (args.output/"report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
