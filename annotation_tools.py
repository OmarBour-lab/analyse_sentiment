#!/usr/bin/env python3
"""Outils pour comparer des exports d’annotation et produire des séquences BIO.

Accord sur les 200 doubles annotations :
* kappa présence : binaire présent/absent pour chaque aspect et moyenne macro ;
* kappa aspect-polarité : catégories ABSENT, POS, NEG, NEU ou MULTIPLE,
  calculées par avis et par aspect ;
* kappa de polarité conditionnel : uniquement les unités où les deux annotateurs
  ont détecté l'aspect et ont chacun une seule polarité.

Le convertisseur BIO reçoit un export de labels au format pris en charge.
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ASPECTS = ("PRIX", "LIVRAISON", "QUALITE", "SERVICE")
POLARITIES = ("POS", "NEG", "NEU")
FLAGS = ("ironie", "aspect_implicite", "negation")
TOKEN_RX = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def review_id(task):
    data = task.get("data", {})
    return str(data.get("review_id", task.get("id")))


def selected_annotation(task, index=0):
    annotations = task.get("annotations") or task.get("completions") or []
    if not annotations:
        return None
    if index >= len(annotations):
        return None
    annotation = annotations[index]
    if annotation.get("was_cancelled"):
        return None
    return annotation


def parse_result(annotation):
    spans, flags = set(), set()
    if annotation is None:
        return spans, flags
    for result in annotation.get("result", []):
        value = result.get("value", {})
        if result.get("from_name") == "label" or result.get("type") == "labels":
            labels = value.get("labels", [])
            if not labels:
                continue
            label = labels[0]
            if "_" not in label:
                continue
            aspect, polarity = label.rsplit("_", 1)
            if aspect in ASPECTS and polarity in POLARITIES:
                spans.add((value.get("start"), value.get("end"), aspect, polarity))
        elif result.get("from_name") == "flags" or result.get("type") == "choices":
            flags.update(x for x in value.get("choices", []) if x in FLAGS)
    return spans, flags


def tasks_by_id(path, annotation_index=0):
    tasks = read_json(path)
    out = {}
    for task in tasks:
        rid = review_id(task)
        ann = selected_annotation(task, annotation_index)
        if ann is not None:
            spans, flags = parse_result(ann)
            out[rid] = {
                "task": task, "spans": spans, "flags": flags,
                "annotation_metadata": {
                    "provenance": ann.get("provenance") if ann else None,
                    "type_annotation": ann.get("type_annotation") if ann else None,
                },
            }
    return out


def cohen_kappa(a, b):
    if not a or len(a) != len(b):
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1 - expected)


def kappa_report(a, b):
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("Aucune tâche complétée en commun entre les deux exports.")
    def annotator_metadata(rows, common_ids):
        metadata = [rows[rid].get("annotation_metadata", {}) for rid in common_ids]
        return {
            "provenance": sorted({m.get("provenance") for m in metadata if m.get("provenance")}),
            "type_annotation": sorted({m.get("type_annotation") for m in metadata if m.get("type_annotation")}),
        }

    annotator_a = annotator_metadata(a, common)
    annotator_b = annotator_metadata(b, common)
    types = set(annotator_a["type_annotation"] + annotator_b["type_annotation"])
    agreement_type = "human_human" if types == {"humaine"} else "mixed_or_unspecified"
    report = {"n_common_completed": len(common), "n_only_a": len(set(a) - set(b)),
              "n_only_b": len(set(b) - set(a)), "annotators": {"a": annotator_a, "b": annotator_b},
              "agreement_type": agreement_type, "per_aspect": {}}
    all_presence_a, all_presence_b = [], []
    all_joint_a, all_joint_b = [], []
    all_polarity_a, all_polarity_b = [], []
    for aspect in ASPECTS:
        pres_a, pres_b, joint_a, joint_b, pol_a, pol_b = [], [], [], [], [], []
        for rid in common:
            labels_a = {pol for _, _, asp, pol in a[rid]["spans"] if asp == aspect}
            labels_b = {pol for _, _, asp, pol in b[rid]["spans"] if asp == aspect}
            pa, pb = bool(labels_a), bool(labels_b)
            pres_a.append(pa); pres_b.append(pb)
            joint_a.append(next(iter(labels_a)) if len(labels_a) == 1 else "MULTIPLE" if labels_a else "ABSENT")
            joint_b.append(next(iter(labels_b)) if len(labels_b) == 1 else "MULTIPLE" if labels_b else "ABSENT")
            if pa and pb and len(labels_a) == 1 and len(labels_b) == 1:
                pol_a.append(next(iter(labels_a))); pol_b.append(next(iter(labels_b)))
        report["per_aspect"][aspect] = {
            "n_reviews": len(common),
            "n_both_present_single_polarity": len(pol_a),
            "kappa_presence": cohen_kappa(pres_a, pres_b),
            "kappa_aspect_polarity": cohen_kappa(joint_a, joint_b),
            "kappa_polarity_conditional": cohen_kappa(pol_a, pol_b),
        }
        all_presence_a.extend(pres_a); all_presence_b.extend(pres_b)
        all_joint_a.extend(joint_a); all_joint_b.extend(joint_b)
        all_polarity_a.extend(pol_a); all_polarity_b.extend(pol_b)
    report["macro_kappa_presence"] = cohen_kappa(all_presence_a, all_presence_b)
    report["kappa_aspect_polarity_all"] = cohen_kappa(all_joint_a, all_joint_b)
    report["kappa_polarity_conditional_all"] = cohen_kappa(all_polarity_a, all_polarity_b)
    for flag in FLAGS:
        left = [flag in a[rid]["flags"] for rid in common]
        right = [flag in b[rid]["flags"] for rid in common]
        report.setdefault("flags", {})[flag] = {"kappa": cohen_kappa(left, right), "n_reviews": len(common)}
    exact = [a[rid]["spans"] == b[rid]["spans"] for rid in common]
    report["exact_span_set_agreement"] = sum(exact) / len(exact)
    return report


def write_bio(input_path, metadata_path, output_path, annotation_index=0):
    tasks = read_json(input_path)
    metadata = {str(r["review_id"]): r for r in read_jsonl(metadata_path)}
    written = 0
    with Path(output_path).open("w", encoding="utf-8", newline="\n") as out:
        for task in tasks:
            rid = review_id(task)
            meta = metadata.get(rid, task.get("data", {}))
            text = task.get("data", {}).get("text", "")
            ann = selected_annotation(task, annotation_index)
            if ann is None:
                continue
            spans, _ = parse_result(ann)
            tokens = [{"text": m.group(), "start": m.start(), "end": m.end(), "tag": "O"}
                      for m in TOKEN_RX.finditer(text)]
            for start, end, aspect, polarity in sorted(spans, key=lambda x: (x[0], x[1], x[2], x[3])):
                if not isinstance(start, int) or not isinstance(end, int) or not (0 <= start < end <= len(text)):
                    raise ValueError(f"Offsets invalides pour {rid}: {(start, end)}")
                label = f"{aspect}_{polarity}"
                overlaps = [i for i, token in enumerate(tokens)
                            if token["start"] < end and token["end"] > start]
                if not overlaps:
                    raise ValueError(f"Span sans token pour {rid}: {(start, end)}")
                if text[start:end] == "":
                    raise ValueError(f"Span vide pour {rid}: {(start, end)}")
                for pos, i in enumerate(overlaps):
                    tag = ("B-" if pos == 0 else "I-") + label
                    if tokens[i]["tag"] != "O" and tokens[i]["tag"] != tag:
                        raise ValueError(f"Spans qui se chevauchent dans {rid}, token {tokens[i]['text']!r}")
                    tokens[i]["tag"] = tag
            record = {
                "review_id": rid,
                "product_id": meta.get("product_id"),
                "domain": meta.get("domain"),
                "split": meta.get("split"),
                "annotation_provenance": (ann or {}).get("provenance") or task.get("annotation_provenance", {}).get("annotator"),
                "annotation_type": (ann or {}).get("type_annotation") or task.get("annotation_provenance", {}).get("type_annotation"),
                "text": text,
                "tokens": [t["text"] for t in tokens],
                "offsets": [[t["start"], t["end"]] for t in tokens],
                "bio_tags": [t["tag"] for t in tokens],
                "labels": sorted({t["tag"][2:] for t in tokens if t["tag"] != "O"}),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    kp = sub.add_parser("kappa", help="Comparer deux exports d’annotation indépendants")
    kp.add_argument("--annotator-a", required=True)
    kp.add_argument("--annotator-b", required=True)
    kp.add_argument("--output", default="data_marc/kappa_report.json")
    kp.add_argument("--annotation-index", type=int, default=0)
    bp = sub.add_parser("to-bio", help="Convertir un export d’annotation en JSONL tokens/BIO")
    bp.add_argument("--input", required=True)
    bp.add_argument("--metadata", default="data_marc/to_annotate.jsonl")
    bp.add_argument("--output", default="data_marc/absa_bio.jsonl")
    bp.add_argument("--annotation-index", type=int, default=0)
    args = parser.parse_args()
    if args.command == "kappa":
        a = tasks_by_id(args.annotator_a, args.annotation_index)
        b = tasks_by_id(args.annotator_b, args.annotation_index)
        report = kappa_report(a, b)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        count = write_bio(args.input, args.metadata, args.output, args.annotation_index)
        print(f"Écrits : {count} avis dans {args.output}")


if __name__ == "__main__":
    main()
