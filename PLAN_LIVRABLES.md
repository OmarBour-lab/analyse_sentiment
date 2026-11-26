# Plan de livrables — ABSA français avec adaptation de domaine

## État actuel

| Livrable / exigence | État | Fichier / résultats |
|---|---|---|
| Source et description du corpus français | Fait | `data_marc/SOURCE.md` ; miroir MARC, révision épinglée, provenance et réserves de licence. |
| Échantillon avec splits groupés par produit | Fait | `data_marc/to_annotate.jsonl` ; 1 200 avis initialement, dont 1 000 annotés par Humain B. Dans les 1 000 BIO : électronique 348/76/76, mode 353/76/71 (train/dev/test). |
| κ de Cohen sur 200 avis communs | Calculé | `data_marc/kappa_report.json`; κ catégoriel global 0,976, κ présence macro 0,989, accord exact spans 0,355. Préciser l’aide modèle lors de la complétion de l’annotation A. |
| Baseline TF-IDF + LR et modèles CamemBERT | Fait | Trois graines, même macro-F1 par avis sur 12 labels ; pipeline dépasse baseline, tableau dans `results/comparison_3seeds.csv`. |
| Adaptation électronique ↔ mode | Fait | Quatre configurations par modèle et trois graines ; `results/transfer_drops_3seeds.csv`. Pipeline : perte moyenne 0,003 électronique→mode ; gain 0,035 mode→électronique. |
| Ablation domaine | Fait, résultat négatif | DAPT MLM sur 1 500 textes cible, seed 42 ; détérioration de 0,067 et 0,010. Pseudo-labels examinés au seuil 0,75 : aucun assez confiant pour l’entraînement. |
| Ablation ironie synthétique | Exploratoire | 100 exemples ajoutés uniquement au train du modèle de polarité ; test réel distinct. Une graine : macro-F1 électronique 0,494→0,601 et transfert mode 0,498→0,504. Labels attendus non vérifiés manuellement. |
| F1 par classe, confusion, bootstrap | Fait | 40 rapports dans `results/evaluation/`, 1 000 réplications bootstrap. |
| Erreurs : ironie, négation, implicite | Fait, support ironie limité | `results/analysis/`; seulement deux avis test annotés ironiques. |
| Agrégation produit | Fait | Quatre exports test seed 42 sous `results/product_aggregation_*.jsonl`. |
| Dashboard Streamlit | Retiré | Complément facultatif absent du cadre de rendu ; supprimé lors du nettoyage. |
| Notebook unique entièrement exécuté | Sorties générées et validé ; à relancer dans Jupyter | `notebooks/absa_fr_adaptation.ipynb`, 32 cellules / 15 cellules de code, toutes exécutées séquentiellement et sorties visibles. Nbconvert a bloqué au lancement du kernel dans l’environnement Codex ; refaire une exécution réelle dans Jupyter ou Colab avant remise. |
| Préparation de l’article ≤7 pages | Notes structurées prêtes ; article final non rédigé | `CONTENU_ARTICLE.md` rassemble corpus, annotations, méthode, résultats, limites, éthique, références et contrôles à finir. |

## Données et protocole figés

- Source : miroir communautaire du Multilingual Amazon Reviews Corpus, français, révision déclarée dans `data_marc/SOURCE.md`; les champs `product_id`/catégorie sont conservés.
- Domaines : électronique et mode. Les partitions sont groupées par produit afin d’éviter les fuites.
- Cibles : aspect PRIX/LIVRAISON/QUALITE/SERVICE et polarité POS/NEG/NEU.
- Métrique principale : macro-F1 par avis sur les 12 couples aspect-polarité. Le F1 de séquence BIO est secondaire.
- Modèles principaux : TF-IDF + régression logistique, pipeline CamemBERT aspect→polarité, CamemBERT joint token classification BIO.
- Le pipeline et le joint sont comparés avec trois graines, domaines source/cible identiques et sélection des époques sur dev.
- Données synthétiques d’ironie : train-only et analysées dans une ablation à part. Elles ne doivent jamais rejoindre le test réel ni être décrites comme validées humainement.
- Aucune API LLM externe. Les annotations A/B sont documentées avec leur provenance réelle ; l’assistance de modèle dans la complétion A doit apparaître dans les limites.

## Inventaire des fichiers de résultat

- `results/comparison_runs.csv` et `results/comparison_3seeds.csv` : résultats unitaires et moyenne/écart-type.
- `results/classwise_f1_3seeds.csv` : F1 des 12 classes.
- `results/transfer_drops_3seeds.csv` : différence domaine source→cible.
- `results/adaptation_ablation.csv` : sans DAPT vs DAPT.
- `results/synthetic_irony_ablation.csv` : sans/avec synthétiques.
- `results/evaluation/` : rapports par run, confusions binaires par classe, intervalles bootstrap 95 % et avis erronés.
- `results/analysis/` : taux d’erreur sur sous-groupes ironie, négation et aspect implicite.
- `results/product_aggregation_*.jsonl` : opinions/polarités agrégées par produit.
- `results/baseline/`, `results/joint/`, `results/pipeline/`, `results/dapt/`, `results/dapt_absa/` : prédictions et mesures conservées ; checkpoints, poids, fichiers joblib et journaux supprimés pour alléger le dossier après les expériences.

## Contrôles à faire avant la remise finale

1. Exécuter le notebook dans Jupyter/Colab avec les sorties déjà créées, vérifier un run complet du haut vers le bas et conserver un seul `.ipynb`.
2. Vérifier les conditions de redistribution/licence de MARC et du miroir ; inspecter/anonymiser les textes avant partage.
3. Si les exemples synthétiques sont présentés comme annotés, faire vérifier textes, aspects et polarités. À défaut, les décrire comme labels attendus faibles, train-only et exploratoires.
4. Utiliser `CONTENU_ARTICLE.md` comme dossier de préparation, puis rédiger l’article final de 7 pages maximum avec données, métriques, moyennes/écarts-types, DAPT négatif, ablation synthétique exploratoire, limite du faible support ironie, analyse d’erreurs, aspects éthiques et références.

## Trame réservée à l’article (non rédigée)

1. Introduction et problème.
2. Bref état de l’art : ABSA, CamemBERT, transfert de domaine.
3. Corpus, provenance, nettoyage, splits, schéma d’annotation et κ.
4. Baseline, pipeline, modèle joint et DAPT.
5. Résultats macro-F1/F1 par classe, transferts et ablations.
6. Analyse d’erreurs (négation, ironie, implicite), limites, éthique.
7. Conclusion et références — total final ≤7 pages.
