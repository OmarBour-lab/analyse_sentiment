#!/usr/bin/env python3
"""
Préparation des données pour l'ABSA en français (avis produits).

Étapes :
  1. Récupération du corpus Amazon Reviews Multi français avec métadonnées produit
     (miroir Hugging Face goosmanlei/amazon_reviews_multi, config fr, ou --input)
  2. Nettoyage (HTML, URL, guillemets, ponctuation répétée, espaces...)
  3. Filtrage (longueur, langue approx., doublons)
  4. Attribution d'un domaine produit (catégorie si dispo, sinon mots-clés)
  5. Features faibles : aspects (lexique), contraste, négation, ironie candidate
  6. Échantillon stratifié à annoter + sous-ensemble double annotation (kappa)
  7. Exports : JSONL, tâches JSON pour l'outil d'annotation local, corpus non annoté par domaine (DAPT)

Usage :
  pip install datasets pandas numpy
  python prepare_data.py --domains electronique,mode --n-annot 1200 --n-double 200
  python prepare_data.py --input mes_avis.jsonl      # si pas d'accès à Hugging Face
"""
import argparse
import html
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

HF_CANDIDATES = [
    ("goosmanlei/amazon_reviews_multi", "fr", "a7b1fa9703f1f930d5c8e1a65c5d2774aaab0c85"),
]

ASPECTS = ["PRIX", "LIVRAISON", "QUALITE", "SERVICE"]
POLARITIES = ["POS", "NEG", "NEU"]

# --------------------------------------------------------------------------- #
# Lexiques (heuristiques faibles : sert à stratifier l'échantillon, PAS de label)
# --------------------------------------------------------------------------- #
ASPECT_RX = {
    "PRIX": r"\b(prix|co[uû]t\w*|cher|ch[eè]re\w*|tarif\w*|euros?|rapport qualit[eé]|abordable|promo\w*|bon march[eé]|arnaque\w*)\b|€",
    "LIVRAISON": r"\b(livr\w*|exp[eé]di\w*|colis|emballage\w*|d[eé]lai\w*|transporteur\w*|retard\w*|chronopost|colissimo|mondial relay)\b",
    "QUALITE": r"\b(qualit[eé]\w*|solide\w*|fragile\w*|cass[eé]\w*|d[eé]fectueu\w*|mati[eè]re\w*|finition\w*|durab\w*|robust\w*|fonctionn\w*|panne\w*|plastique|r[eé]sist\w*|us[eé]\w*|d[eé]chir\w*|fuite\w*|abim[eé]\w*)\b",
    "SERVICE": r"\b(vendeur\w*|service client|sav|support|rembours\w*|retour\w*|[eé]change\w*|r[eé]ponse\w*|r[eé]clamation\w*|garantie\w*|r[eé]actif\w*|contact\w*)\b",
}
ASPECT_RX = {k: re.compile(v) for k, v in ASPECT_RX.items()}

CONTRAST_RX = re.compile(
    r"\b(mais|cependant|toutefois|par contre|en revanche|malgr[eé]|n[eé]anmoins|sauf que|dommage que|pourtant)\b"
)
NEGATION_RX = re.compile(r"\b(n'|ne\b)\s*\w+\s+(pas|plus|jamais|rien|aucun\w*)|\b(pas|jamais|aucun\w*)\b")
POS_WORDS_RX = re.compile(
    r"\b(super|g[eé]nial\w*|parfait\w*|bravo|excellent\w*|formidable|magnifique|f[eé]licitations|incroyable)\b"
)
NEG_CUES_RX = re.compile(
    r"\b(cass[eé]\w*|retard\w*|panne\w*|d[eé]fectueu\w*|nul\w*|arnaque\w*|jamais|abim[eé]\w*|inutilisable|d[eé]chir\w*)\b|ne (marche|fonctionne)"
)

# Mots-clés NON ambigus uniquement (pas de "taille", "ceinture", "casque", "enceinte", "lit"...)
DOMAIN_KEYWORDS = {
    "electronique": ["écran", "batterie", "chargeur", "câble", "usb", "bluetooth", "écouteurs", "smartphone",
                     "iphone", "samsung", "ordinateur", "pc portable", "clavier", "wifi", "hdmi", "carte sd",
                     "imprimante", "tablette", "ipad", "appareil photo", "montre connectée", "protège-écran",
                     "film protecteur", "adaptateur", "powerbank", "coque"],
    "maison": ["cuisine", "poêle", "casserole", "aspirateur", "matelas", "couette", "draps", "rideau", "lampe",
               "chaise", "canapé", "assiette", "cafetière", "mixeur", "vaisselle", "serviette"],
    "mode": ["chaussures", "pantalon", "robe", "t-shirt", "tee-shirt", "tee shirt", "pull", "veste", "chaussettes",
             "baskets", "sac à main", "sandales", "manteau", "jean", "collant", "maillot", "bijou", "bracelet",
             "collier", "jupe", "chemise", "écharpe", "bonnet", "gants", "legging", "short", "sweat", "blouson",
             "bottes", "escarpins", "soutien-gorge", "lunettes de soleil"],
}
DOMAIN_RX = {
    d: [re.compile(r"\b" + re.escape(w) + r"\b") for w in ws] for d, ws in DOMAIN_KEYWORDS.items()
}
# Produits hors périmètre (livres, médias, puériculture...) : exclus pour garder des domaines propres
OUT_OF_SCOPE_RX = re.compile(
    r"\b(livre|roman|auteur|lecture|lire|film|dvd|cd|album|chanson|jeu|jeux|b[eé]b[eé]|enfant|rasoir|voiture|si[eè]ge auto)\b"
)
# Catégories d'origine de amazon_reviews_multi (si la colonne product_category existe)
CATEGORY_MAP = {
    "electronique": ["electronics", "wireless", "pc", "camera"],
    "maison": ["home", "kitchen", "furniture", "home_improvement", "lawn_and_garden"],
    "mode": ["apparel", "shoes", "luggage", "jewelry", "watch"],
}

FR_STOP = set(
    "le la les un une des de du et est pas pour que qui ce cette je j il elle mais très ne en au avec sur dans "
    "ai suis sont nous vous mon ma mes ton son sa ses se si plus par ça c d l n s t m qu à été produit".split()
)

URL_RX = re.compile(r"https?://\S+|www\.\S+")
TAG_RX = re.compile(r"<[^>]+>")


# --------------------------------------------------------------------------- #
# 1. Chargement
# --------------------------------------------------------------------------- #
def load_raw(input_path):
    if input_path:
        p = Path(input_path)
        return pd.read_json(p, lines=True) if p.suffix in (".jsonl", ".json") else pd.read_csv(p)
    from datasets import load_dataset

    last_err = None
    for repo, cfg, revision in HF_CANDIDATES:
        try:
            print(f"[load] {repo} {cfg or ''} @ {revision}")
            ds = load_dataset(repo, cfg, revision=revision) if cfg else load_dataset(repo, revision=revision)
            frames = [ds[s].to_pandas().assign(split_orig=s) for s in ds]
            raw = pd.concat(frames, ignore_index=True)
            required = {"product_id", "product_category"}
            if not required.issubset(raw.columns):
                raise ValueError(f"La source doit fournir les champs {sorted(required)} pour le protocole retenu.")
            return raw
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[load] échec {repo}: {e}")
    raise SystemExit(f"Impossible de charger le dataset ({last_err}). Utilisez --input fichier.jsonl|csv")


def normalize_columns(raw):
    df = pd.DataFrame(index=raw.index)
    if "review_body" in raw:
        title = raw["review_title"].fillna("") if "review_title" in raw else ""
        df["text_raw"] = (title + ". " + raw["review_body"].fillna("")) if "review_title" in raw else raw["review_body"]
    elif "text" in raw:
        df["text_raw"] = raw["text"]
    else:
        raise SystemExit(f"Colonne texte introuvable. Colonnes: {list(raw.columns)}")

    if "stars" in raw:
        df["stars"] = pd.to_numeric(raw["stars"], errors="coerce")
    elif "label" in raw:
        lab = pd.to_numeric(raw["label"], errors="coerce")
        df["stars"] = lab + 1 if lab.min() == 0 else lab
    else:
        df["stars"] = np.nan

    df["category"] = raw["product_category"] if "product_category" in raw else None
    df["product_id"] = raw["product_id"].astype("string") if "product_id" in raw else None
    df["source_split"] = raw["split_orig"] if "split_orig" in raw else None
    id_column = "review_id" if "review_id" in raw else "id" if "id" in raw else None
    df["review_id"] = raw[id_column].astype(str) if id_column else raw.index.astype(str)
    return df


# --------------------------------------------------------------------------- #
# 2. Nettoyage
# --------------------------------------------------------------------------- #
def clean_text(t):
    t = html.unescape(str(t))
    t = TAG_RX.sub(" ", t)
    t = unicodedata.normalize("NFC", t)
    t = URL_RX.sub(" ", t)
    for a, b in {"’": "'", "‘": "'", "`": "'", "“": '"', "”": '"', "«": '"', "»": '"', "\u00a0": " "}.items():
        t = t.replace(a, b)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)      # espace avant ponctuation
    t = re.sub(r"([!?])\1{2,}", r"\1\1", t)      # !!!!! -> !!
    t = re.sub(r"\.{4,}", "...", t)              # ........ -> ...
    t = re.sub(r"(.)\1{4,}", r"\1\1\1", t)       # coooool -> cooool (limite à 3)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def looks_french(t):
    toks = re.findall(r"\w+", t.lower())
    if not toks:
        return False
    return sum(w in FR_STOP for w in toks) / len(toks) >= 0.15


def split_sentences(t):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Ý\"'])", t)
    return [p for p in parts if p.strip()]


# --------------------------------------------------------------------------- #
# 3. Domaine et features faibles
# --------------------------------------------------------------------------- #
def assign_domain(text, category=None):
    if isinstance(category, str):
        c = category.lower()
        for dom, cats in CATEGORY_MAP.items():
            if any(k in c for k in cats):
                return dom
        # Si la source fournit une catégorie, ne pas réassigner silencieusement
        # les catégories hors périmètre à partir de mots du corps de l'avis.
        return None
    low = text.lower()
    if OUT_OF_SCOPE_RX.search(low):
        return None
    # nombre de mots-clés distincts par domaine ; on exige un seul domaine représenté
    scores = {d: sum(bool(rx.search(low)) for rx in rxs) for d, rxs in DOMAIN_RX.items()}
    hit = [d for d, s in scores.items() if s > 0]
    return hit[0] if len(hit) == 1 else None


def add_features(df):
    low = df["text"].str.lower()
    for a, rx in ASPECT_RX.items():
        df[f"hit_{a}"] = low.map(lambda s, rx=rx: bool(rx.search(s)))
    df["n_aspects"] = df[[f"hit_{a}" for a in ASPECTS]].sum(axis=1)
    df["has_contrast"] = low.map(lambda s: bool(CONTRAST_RX.search(s)))
    df["has_negation"] = low.map(lambda s: bool(NEGATION_RX.search(s)))
    # Un contraste explicite n'est pas une preuve d'ironie : on garde ces avis
    # dans la strate contraste, même si les deux polarités coexistent.
    df["ironie_candidate"] = (
        low.map(lambda s: bool(POS_WORDS_RX.search(s)))
        & low.map(lambda s: bool(NEG_CUES_RX.search(s)))
        & ~df["has_contrast"]
        & (df["stars"] <= 2)
    )
    return df


def assign_bucket(r):
    if r["ironie_candidate"]:
        return "ironie_candidate"
    if r["has_contrast"]:
        return "contraste_multi"
    if r["has_negation"] and r["n_aspects"] >= 1:
        return "negation"
    if r["n_aspects"] >= 2:
        return "multi"
    if r["n_aspects"] == 1:
        return "mono"
    return "sans_aspect"


BUCKET_QUOTAS = {"ironie_candidate": 0.02, "contraste_multi": 0.18, "negation": 0.12, "multi": 0.25, "mono": 0.25, "sans_aspect": 0.15}


# --------------------------------------------------------------------------- #
# 4. Échantillonnage stratifié
# --------------------------------------------------------------------------- #
def sample_for_annotation(df, domains, n, max_words_annot, seed):
    parts = []
    per_dom = n // len(domains)
    for d in domains:
        pool = df[(df["domain"] == d) & df["n_words"].between(8, max_words_annot)]
        chosen = []
        for b, q in BUCKET_QUOTAS.items():
            sub = pool[pool["bucket"] == b]
            chosen.append(sub.sample(min(len(sub), round(q * per_dom)), random_state=seed))
        sel = pd.concat(chosen)
        if len(sel) < per_dom:  # complète avec le reste du pool
            rest = pool.drop(sel.index)
            sel = pd.concat([sel, rest.sample(min(len(rest), per_dom - len(sel)), random_state=seed)])
        print(f"[sample] {d}: pool={len(pool)} -> {len(sel)}")
        parts.append(sel)
    return pd.concat(parts)


def assign_splits(sample, seed):
    """70/15/15 train/dev/test, par domaine, sans répartir un produit entre splits."""
    rng = np.random.default_rng(seed)
    sample = sample.copy()
    sample["split"] = "train"
    for d, idx in sample.groupby("domain").groups.items():
        domain_rows = sample.loc[list(idx)]
        n = len(domain_rows)
        if "product_id" in domain_rows and domain_rows["product_id"].notna().any():
            group_ids = domain_rows["product_id"].fillna(domain_rows["review_id"]).astype(str)
        else:
            group_ids = domain_rows["review_id"].astype(str)
        group_sizes = group_ids.value_counts().to_dict()
        groups = np.array(list(group_sizes), dtype=object)
        rng.shuffle(groups)
        test_groups, dev_groups = set(), set()
        test_count = dev_count = 0
        for product in groups:
            size = group_sizes[product]
            if test_count < int(0.15 * n):
                test_groups.add(product)
                test_count += size
            elif dev_count < int(0.15 * n):
                dev_groups.add(product)
                dev_count += size
        split_ids = group_ids
        sample.loc[split_ids[split_ids.isin(test_groups)].index, "split"] = "test"
        sample.loc[split_ids[split_ids.isin(dev_groups)].index, "split"] = "dev"
    return sample


# --------------------------------------------------------------------------- #
# 5. Exports
# --------------------------------------------------------------------------- #
def export_all(out, df, sample, domains, n_unlabeled):
    out.mkdir(parents=True, exist_ok=True)
    keep = ["review_id", "product_id", "source_split", "category", "text", "stars", "domain", "n_words", "n_aspects", "bucket",
            "has_contrast", "has_negation", "ironie_candidate"]

    df[keep].to_json(out / "reviews_clean.jsonl", orient="records", lines=True, force_ascii=False)
    sample[keep + ["split", "double_annot"]].to_json(out / "to_annotate.jsonl", orient="records", lines=True, force_ascii=False)

    tasks = [
        {"id": i, "data": {"text": r.text, "review_id": r.review_id, "product_id": r.product_id,
                           "product_category": r.category, "source_split": r.source_split, "domain": r.domain,
                           "double_annot": bool(r.double_annot)}}
        for i, r in enumerate(sample.itertuples())
    ]
    (out / "annotation_tasks.json").write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")

    # Annotateur B : uniquement le sous-ensemble commun (pour le kappa)
    dbl = [t for t in tasks if t["data"]["double_annot"]]
    (out / "annotation_tasks_double.json").write_text(json.dumps(dbl, ensure_ascii=False, indent=1), encoding="utf-8")

    # Corpus non annoté par domaine (pré-entraînement continu MLM / pseudo-labelling)
    used = set(sample["review_id"])
    for d in domains:
        pool = df[(df["domain"] == d) & ~df["review_id"].isin(used)]
        pool = pool.sample(min(len(pool), n_unlabeled), random_state=0)
        (out / f"unlabeled_{d}.txt").write_text("\n".join(pool["text"]), encoding="utf-8")
        print(f"[export] unlabeled_{d}.txt : {len(pool)} avis")


def print_stats(df, sample):
    print("\n=== Stats corpus nettoyé ===")
    print(df["domain"].value_counts(dropna=False).to_string())
    print("\n=== Échantillon à annoter ===")
    print(pd.crosstab(sample["domain"], sample["bucket"]).to_string())
    print("\nÉtoiles:\n", sample["stars"].value_counts().sort_index().to_string())
    print("\nCouverture d'aspects (lexique):\n", sample[[f"hit_{a}" for a in ASPECTS]].mean().round(2).to_string())
    print(f"\nMots/avis : médiane={sample['n_words'].median():.0f}, max={sample['n_words'].max()}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="fichier local .jsonl/.csv (sinon Hugging Face)")
    ap.add_argument("--out", default="data_marc")
    ap.add_argument("--domains", default="electronique,mode", help="2 domaines pour l'adaptation")
    ap.add_argument("--n-annot", type=int, default=1200)
    ap.add_argument("--n-double", type=int, default=200)
    ap.add_argument("--min-words", type=int, default=6)
    ap.add_argument("--max-words", type=int, default=150)
    ap.add_argument("--max-words-annot", type=int, default=80)
    ap.add_argument("--n-unlabeled", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    domains = [d.strip() for d in args.domains.split(",")]

    raw = load_raw(args.input)
    print(f"[raw] {len(raw)} lignes, colonnes={list(raw.columns)}")
    df = normalize_columns(raw)

    df["text"] = df["text_raw"].map(clean_text)
    df["n_words"] = df["text"].str.split().str.len()
    n0 = len(df)
    df = df[df["n_words"].between(args.min_words, args.max_words)]
    df = df[df["text"].map(looks_french)]
    key = df["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df[~key.duplicated()].copy()
    print(f"[clean] {n0} -> {len(df)} avis (longueur, langue, doublons)")

    df["domain"] = [assign_domain(t, c) for t, c in zip(df["text"], df["category"])]
    df = df[df["domain"].isin(domains)].copy()
    print(f"[domain] {len(df)} avis dans {domains}")

    df = add_features(df)
    df["bucket"] = df.apply(assign_bucket, axis=1)
    df["sentences"] = df["text"].map(split_sentences)

    sample = sample_for_annotation(df, domains, args.n_annot, args.max_words_annot, args.seed)
    sample = assign_splits(sample, args.seed)
    dbl_ids = sample.sample(min(args.n_double, len(sample)), random_state=args.seed).index
    sample["double_annot"] = sample.index.isin(dbl_ids)

    print_stats(df, sample)
    export_all(Path(args.out), df, sample, domains, args.n_unlabeled)
    print(f"\nTerminé -> {args.out}/")


if __name__ == "__main__":
    main()
