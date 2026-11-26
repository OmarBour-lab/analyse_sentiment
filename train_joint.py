#!/usr/bin/env python3
"""Fine-tune a CamemBERT token classifier on aspect-polarity BIO labels."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer
from seqeval.metrics import f1_score, classification_report
from evaluation import LABELS, label_metrics


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data_marc/absa_bio_annotateur_b.jsonl")
    p.add_argument("--train-domain", choices=("electronique", "mode"), required=True)
    p.add_argument("--eval-domain", choices=("electronique", "mode"), required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2,
                   help="Petit lot par défaut pour tenir dans les 4 Go de la RTX A500.")
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--model", default="almanach/camembert-base")
    p.add_argument("--output-dir", default="results/joint")
    p.add_argument("--eval-only", action="store_true", help="Réévalue un checkpoint déjà entraîné.")
    p.add_argument("--checkpoint-dir", default=None,
                   help="Checkpoint source facultatif pour évaluer le modèle sur un autre domaine.")
    p.add_argument("--extra-train", default=None,
                   help="JSONL de pseudo-labels cibles, train-only, à ajouter au supervisé source.")
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_jsonl(a.data)
    tags = sorted({tag for row in rows for tag in row["bio_tags"]} | {"O"})
    tag2id = {tag: i for i, tag in enumerate(tags)}
    id2tag = {i: tag for tag, i in tag2id.items()}
    tokenizer = AutoTokenizer.from_pretrained(a.model, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise RuntimeError("Un tokenizer rapide est requis pour aligner les labels BIO.")

    def encode(row):
        enc = tokenizer(row["tokens"], is_split_into_words=True, truncation=True,
                        max_length=a.max_length, return_tensors="pt")
        aligned = []
        previous = None
        for word_id in enc.word_ids(0):
            if word_id is None:
                aligned.append(-100)
            elif word_id != previous:
                aligned.append(tag2id[row["bio_tags"][word_id]])
            else:
                aligned.append(-100)
            previous = word_id
        return {"input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(aligned, dtype=torch.long), "gold": row["bio_tags"]}

    train_rows = [r for r in rows if r["domain"] == a.train_domain and r["split"] == "train"]
    extra_rows = read_jsonl(a.extra_train) if a.extra_train else []
    train_rows.extend(extra_rows)
    dev_rows = [r for r in rows if r["domain"] == a.train_domain and r["split"] == "dev"]
    eval_rows = [r for r in rows if r["domain"] == a.eval_domain and r["split"] == "test"]
    if not train_rows or not dev_rows or not eval_rows:
        raise ValueError(f"Splits vides: train={len(train_rows)}, dev={len(dev_rows)}, test={len(eval_rows)}")
    train_enc = [encode(r) for r in train_rows]
    dev_enc = [encode(r) for r in dev_rows]
    eval_enc = [encode(r) for r in eval_rows]

    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        result = {}
        for key, pad in (("input_ids", tokenizer.pad_token_id), ("attention_mask", 0), ("labels", -100)):
            result[key] = torch.stack([torch.nn.functional.pad(x[key], (0, max_len-len(x[key])), value=pad) for x in batch])
        return result

    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    slug=f"{a.train_domain}_to_{a.eval_domain}_{a.seed}"
    checkpoint = out/f"model_{slug}"
    if a.eval_only:
        model = AutoModelForTokenClassification.from_pretrained(a.checkpoint_dir or checkpoint, local_files_only=True)
    else:
        model = AutoModelForTokenClassification.from_pretrained(
            a.model, num_labels=len(tags), id2label=id2tag, label2id=tag2id,
            local_files_only=True, ignore_mismatched_sizes=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loader = DataLoader(train_enc, batch_size=a.batch_size, shuffle=True, collate_fn=collate)
    best_dev_f1 = -1.0
    best_epoch = 0
    best_state = None

    def infer(encoded):
        model.eval(); gold_sequences=[]; pred_sequences=[]
        eval_loader = DataLoader(encoded, batch_size=a.batch_size, shuffle=False, collate_fn=collate)
        with torch.no_grad():
            for batch in eval_loader:
                gold = batch["labels"]
                inputs = {k:v.to(device) for k,v in batch.items() if k != "labels"}
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    logits = model(**inputs).logits.argmax(-1).cpu()
                for g, pred in zip(gold, logits):
                    keep = g.ne(-100)
                    gold_sequences.append([id2tag[int(x)] for x in g[keep]])
                    pred_sequences.append([id2tag[int(x)] for x in pred[keep]])
        return gold_sequences, pred_sequences

    def review_f1(rows_for_score, sequences):
        pred_sets = [{tag[2:] for tag in seq if tag.startswith(("B-", "I-")) and tag[2:] in LABELS}
                     for seq in sequences]
        gold_sets = [{label for label in row.get("labels", []) if label in LABELS}
                     for row in rows_for_score]
        return label_metrics(gold_sets, pred_sets)["macro_f1_12_labels"]

    for epoch in range(0 if a.eval_only else a.epochs):
        model.train(); losses = []
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            losses.append(float(loss.detach().cpu()))
        print(f"epoch={epoch+1} mean_loss={np.mean(losses):.4f}")
        dev_gold, dev_pred = infer(dev_enc)
        score = review_f1(dev_rows, dev_pred)
        print(f"epoch={epoch+1} dev_review_macro_f1={score:.4f}")
        if score > best_dev_f1:
            best_dev_f1, best_epoch = score, epoch + 1
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if not a.eval_only and best_state is not None:
        model.load_state_dict(best_state)
    gold_sequences, pred_sequences = infer(eval_enc)
    report_text = classification_report(gold_sequences, pred_sequences, zero_division=0)
    predicted_sets = []
    for sequence in pred_sequences:
        predicted_sets.append({tag[2:] for tag in sequence
                               if tag.startswith(("B-", "I-")) and tag[2:] in LABELS})
    gold_sets = [{label for label in row.get("labels", []) if label in LABELS} for row in eval_rows]
    review_metrics = label_metrics(gold_sets, predicted_sets)
    result = {"model":"camembert_joint_token_classification", "train_domain":a.train_domain,
              "eval_domain":a.eval_domain, "seed":a.seed, "epochs":a.epochs,
              "selected_epoch":best_epoch if not a.eval_only else None,
              "dev_review_macro_f1":best_dev_f1 if not a.eval_only else None,
              "n_train":len(train_rows), "n_eval":len(eval_rows), "device":str(device),
              "n_extra_train":len(extra_rows),
              "token_micro_f1":f1_score(gold_sequences,pred_sequences),
              "token_macro_f1":f1_score(gold_sequences,pred_sequences,average="macro",zero_division=0),
              "review_macro_f1_12_labels":review_metrics["macro_f1_12_labels"],
              "review_per_label":review_metrics["per_label"], "report":report_text,
              "labels":tags}
    (out/f"metrics_{slug}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    prediction_rows=[]
    for row, seq in zip(eval_rows, pred_sequences):
        prediction_rows.append({"review_id":row["review_id"], "product_id":row.get("product_id"),
                                "domain":row["domain"], "split":row["split"], "text":row["text"],
                                "pred_labels":sorted({tag[2:] for tag in seq
                                    if tag.startswith(("B-","I-")) and tag[2:] in LABELS})})
    with (out/f"predictions_{slug}.jsonl").open("w",encoding="utf-8") as f:
        for row in prediction_rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    if not a.eval_only:
        model.save_pretrained(checkpoint); tokenizer.save_pretrained(checkpoint)
    print(json.dumps({k:v for k,v in result.items() if k != "report"},ensure_ascii=False,indent=2))
    print(report_text)


if __name__ == "__main__":
    main()
