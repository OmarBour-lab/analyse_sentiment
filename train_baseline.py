#!/usr/bin/env python3
"""Baseline TF-IDF + régression logistique multi-label pour l’ABSA.

Le script attend le JSONL arbitré produit par annotation_tools.py to-bio.
Il entraîne sur un domaine et peut évaluer sur le même domaine ou sur l’autre.
"""
import argparse
import json
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from evaluation import LABELS, label_metrics, read_jsonl, label_set


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data_marc/absa_bio.jsonl")
    ap.add_argument("--train-domain", choices=("electronique", "mode"), required=True)
    ap.add_argument("--eval-domain", choices=("electronique", "mode"), required=True)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="results/baseline")
    args = ap.parse_args()

    rows = read_jsonl(args.data)
    train = [r for r in rows if r.get("domain") == args.train_domain and r.get("split") == args.train_split]
    evaluate = [r for r in rows if r.get("domain") == args.eval_domain and r.get("split") == args.eval_split]
    if not train or not evaluate:
        raise SystemExit(f"Données insuffisantes : train={len(train)}, évaluation={len(evaluate)}. Vérifier les annotations/splits.")
    texts = [r.get("text", " ".join(r.get("tokens", []))) for r in train]
    eval_texts = [r.get("text", " ".join(r.get("tokens", []))) for r in evaluate]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=80000,
                                 sublinear_tf=True, strip_accents=None)
    x_train = vectorizer.fit_transform(texts)
    x_eval = vectorizer.transform(eval_texts)
    y_sets = [label_set(r) for r in train]
    models, predicted_sets = {}, [set() for _ in evaluate]
    for label in LABELS:
        y = [int(label in labels) for labels in y_sets]
        if len(set(y)) == 1:
            model = DummyClassifier(strategy="constant", constant=y[0])
        else:
            model = LogisticRegression(max_iter=2000, class_weight="balanced",
                                       solver="liblinear", random_state=args.seed)
        model.fit(x_train, y)
        models[label] = model
        pred = model.predict(x_eval)
        for i, value in enumerate(pred):
            if int(value): predicted_sets[i].add(label)

    outdir = Path(args.output_dir); outdir.mkdir(parents=True, exist_ok=True)
    slug = f"{args.train_domain}_to_{args.eval_domain}_{args.seed}"
    pred_path = outdir / f"predictions_{slug}.jsonl"
    with pred_path.open("w", encoding="utf-8", newline="\n") as f:
        for row, labels in zip(evaluate, predicted_sets):
            record = {k: row.get(k) for k in ("review_id", "product_id", "domain", "split", "text")}
            record["pred_labels"] = sorted(labels)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    gold_sets = [label_set(r) for r in evaluate]
    report = {"model": "tfidf_logistic_regression", "train_domain": args.train_domain,
              "eval_domain": args.eval_domain, "train_split": args.train_split,
              "eval_split": args.eval_split, "seed": args.seed,
              "n_train": len(train), "n_eval": len(evaluate),
              "metrics": label_metrics(gold_sets, predicted_sets)}
    metrics_path = outdir / f"metrics_{slug}.json"
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    import joblib
    joblib.dump({"vectorizer": vectorizer, "models": models, "labels": LABELS}, outdir / f"model_{slug}.joblib")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Prédictions : {pred_path}")
    print(f"Modèle : {outdir / f'model_{slug}.joblib'}")


if __name__ == "__main__":
    main()
