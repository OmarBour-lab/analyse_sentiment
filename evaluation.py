#!/usr/bin/env python3
"""Évaluation ABSA comparable au niveau avis + bootstrap macro-F1.

Gold JSONL : sortie arbitrée de annotation_tools.py to-bio.
Prédictions JSONL : une ligne par review_id et champ pred_labels.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

ASPECTS = ("PRIX", "LIVRAISON", "QUALITE", "SERVICE")
POLARITIES = ("POS", "NEG", "NEU")
LABELS = tuple(f"{a}_{p}" for a in ASPECTS for p in POLARITIES)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def label_set(record, predicted=False):
    keys = ("pred_labels", "labels") if predicted else ("labels",)
    for key in keys:
        if key in record:
            return {x for x in record[key] if x in LABELS}
    tags = record.get("bio_tags", [])
    return {tag[2:] for tag in tags if tag.startswith(("B-", "I-")) and tag[2:] in LABELS}


def label_metrics(gold_sets, pred_sets, indexes=None):
    if indexes is None:
        indexes = range(len(gold_sets))
    per_label = {}
    for label in LABELS:
        tp = fp = fn = tn = 0
        for i in indexes:
            g, p = label in gold_sets[i], label in pred_sets[i]
            tp += int(g and p); fp += int(not g and p)
            fn += int(g and not p); tn += int(not g and not p)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                            "precision": precision, "recall": recall, "f1": f1}
    macro_f1 = sum(per_label[x]["f1"] for x in LABELS) / len(LABELS)
    by_aspect = {}
    for aspect in ASPECTS:
        metrics = [per_label[f"{aspect}_{pol}"] for pol in POLARITIES]
        tp = sum(m["tp"] for m in metrics); fp = sum(m["fp"] for m in metrics); fn = sum(m["fn"] for m in metrics)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        micro_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        by_aspect[aspect] = {"support": sum(m["support"] for m in metrics), "micro_f1": micro_f1,
                             "macro_f1_over_polarities": sum(m["f1"] for m in metrics) / len(metrics)}
    exact = sum(gold_sets[i] == pred_sets[i] for i in indexes) / max(1, len(list(indexes)) if not isinstance(indexes, range) else len(indexes))
    return {"n": len(indexes) if hasattr(indexes, "__len__") else None,
            "macro_f1_12_labels": macro_f1,
            "exact_set_match": exact,
            "per_label": per_label,
            "per_aspect": by_aspect}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", default="results/evaluation.json")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--errors-output", default="results/errors.jsonl")
    args = ap.parse_args()
    gold = read_jsonl(args.gold)
    predicted = read_jsonl(args.predictions)
    pred_by_id = {str(r["review_id"]): r for r in predicted}
    pairs = [(r, pred_by_id[str(r["review_id"])]) for r in gold if str(r["review_id"]) in pred_by_id]
    if not pairs:
        raise SystemExit("Aucun review_id commun entre gold et prédictions.")
    gold, predicted = zip(*pairs)
    gold_sets = [label_set(r) for r in gold]
    pred_sets = [label_set(r, predicted=True) for r in predicted]
    report = {"n_gold": len(read_jsonl(args.gold)), "n_matched": len(gold_sets),
              "n_missing_predictions": len(read_jsonl(args.gold)) - len(gold_sets),
              "metrics": label_metrics(gold_sets, pred_sets)}
    rng = random.Random(args.seed)
    boot = []
    n = len(gold_sets)
    for _ in range(max(0, args.bootstrap)):
        sample = [rng.randrange(n) for _ in range(n)]
        boot.append(label_metrics(gold_sets, pred_sets, sample)["macro_f1_12_labels"])
    if boot:
        boot.sort()
        report["bootstrap_macro_f1_95ci"] = {"replicates": len(boot), "seed": args.seed,
              "low": boot[int(.025 * (len(boot) - 1))], "high": boot[int(.975 * (len(boot) - 1))]}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    errors = []
    for g, p, gs, ps in zip(gold, predicted, gold_sets, pred_sets):
        if gs != ps:
            errors.append({"review_id": g["review_id"], "product_id": g.get("product_id"),
                           "domain": g.get("domain"), "split": g.get("split"),
                           "text": g.get("text", " ".join(g.get("tokens", []))),
                           "gold": sorted(gs), "predicted": sorted(ps),
                           "missing": sorted(gs - ps), "extra": sorted(ps - gs)})
    err_path = Path(args.errors_output); err_path.parent.mkdir(parents=True, exist_ok=True)
    err_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in errors), encoding="utf-8")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"Rapport : {output}; erreurs : {len(errors)} dans {err_path}")


if __name__ == "__main__":
    main()
