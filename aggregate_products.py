#!/usr/bin/env python3
"""Agrège les prédictions ABSA par produit, aspect et polarité."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluation import ASPECTS, POLARITIES, read_jsonl, label_set


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, help="JSONL avec review_id et pred_labels (ou labels)")
    ap.add_argument("--metadata", default="data_marc/reviews_clean.jsonl")
    ap.add_argument("--output", default="results/product_aggregation.jsonl")
    ap.add_argument("--domain", choices=("electronique", "mode"))
    ap.add_argument("--split", help="Filtrer sur un split de prédictions, p.ex. test")
    args = ap.parse_args()
    metadata = {str(r["review_id"]): r for r in read_jsonl(args.metadata)}
    predictions = read_jsonl(args.predictions)
    groups = defaultdict(lambda: {"review_ids": [], "counts": {a: {p: 0 for p in POLARITIES} for a in ASPECTS}})
    for pred in predictions:
        rid = str(pred["review_id"])
        meta = metadata.get(rid, pred)
        domain = meta.get("domain")
        split = pred.get("split", meta.get("split"))
        if args.domain and domain != args.domain: continue
        if args.split and split != args.split: continue
        product = meta.get("product_id")
        if not product: continue
        key = (str(product), domain or "unknown", meta.get("category"))
        group = groups[key]
        group["review_ids"].append(rid)
        labels = label_set(pred, predicted=True)
        for label in labels:
            aspect, polarity = label.rsplit("_", 1)
            group["counts"][aspect][polarity] += 1
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as f:
        for (product, domain, category), group in sorted(groups.items()):
            n_reviews = len(group["review_ids"])
            aspects = {}
            for aspect in ASPECTS:
                counts = group["counts"][aspect]
                expressed = counts["POS"] + counts["NEG"] + counts["NEU"]
                aspects[aspect] = {
                    **counts,
                    "n_opinions": expressed,
                    "sentiment_score": ((counts["POS"] - counts["NEG"]) / expressed) if expressed else None,
                }
            row = {"product_id": product, "domain": domain, "category": category,
                   "n_reviews": n_reviews, "aspects": aspects,
                   "review_ids": group["review_ids"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Produits agrégés : {len(groups)}; fichier : {output}")


if __name__ == "__main__":
    main()
