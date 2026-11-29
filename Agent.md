# Agent — suivi du projet ABSA français

Document vivant de référence : décisions prises, état réel, preuves, résultats et travaux restants. Le mettre à jour à chaque avancée. L’article final reste à rédiger ; le dossier de préparation est `CONTENU_ARTICLE.md`.

## Sujet et objectifs

Analyse de sentiment par aspect en français avec adaptation de domaine : détecter PRIX, LIVRAISON, QUALITE et SERVICE, puis la polarité POS/NEG/NEU. Comparer baseline TF-IDF + régression logistique, pipeline CamemBERT (aspects puis polarité) et CamemBERT joint en BIO. Mesurer le transfert entre électronique et mode, analyser négation/ironie/aspects implicites, agréger les résultats par produit.

## Cadre du cours

- Un notebook Python unique, exécuté et avec sorties visibles.
- Un article de 7 pages maximum, comprenant problème, état de l’art, données, méthode, expériences, résultats, erreurs, limites, éthique et références.
- Données et provenance citées ; baseline et modèle avancé comparés sur la même métrique ; adaptation de domaine ; au moins une ablation ; analyse d’erreurs.
 - L’article final n’est pas rédigé. À la demande de l’utilisateur, `CONTENU_ARTICLE.md` rassemble les éléments factuels, résultats et limites utiles à sa rédaction.

## Décisions et protocole

- Domaine source/cible : électronique ↔ mode.
- Corpus : miroir communautaire français du MARC, `goosmanlei/amazon_reviews_multi`, révision `a7b1fa9703f1f930d5c8e1a65c5d2774aaab0c85`. Les détails/source et les conditions à vérifier avant diffusion figurent dans `data_marc/SOURCE.md`.
- `product_id` et catégorie sont conservés ; les splits sont groupés par produit.
- Lot initial : 1 200 avis, 600 par domaine. Humain B a annoté 1 000 avis. Le sous-ensemble du BIO exploitable compte 701 train, 152 dev et 147 test.
- La provenance de B est humaine. A est également déclarée humaine par l’utilisateur ; un collègue a utilisé le modèle transmis pour compléter des champs manquants. Ne pas présenter cette aide comme absence d’assistance ; le rapport de κ porte sur les labels transmis et cette limite doit être discutée.
- Aucun service/API LLM externe n’est utilisé. Label Studio et les outils d’annotation locaux ont été retirés ; `annotation_tools.py` reste pour κ et BIO.
- Aspect/polarité : PRIX, LIVRAISON, QUALITE, SERVICE × POS, NEG, NEU.
- Les 100 exemples d’ironie sont synthétiques, distincts des avis MARC. Les labels sont des interprétations attendues non revues manuellement. Ils ne sont jamais utilisés dans le test réel ; ils n’interviennent que dans une ablation train-only du modèle de polarité.
- Métrique primaire commune : macro-F1 au niveau avis sur les 12 labels aspect-polarité. F1 BIO strict en métrique secondaire. Trois graines pour les modèles principaux, sélection d’époque sur dev.
- Modèle de base `almanach/camembert-base` chargé localement. RTX A500 Laptop, 4 Go VRAM ; PyTorch CUDA 12.8, précision mixte FP16 et batch réduit.

## État des tâches

| # | Étape | État | Preuve / détail |
|---|---|---|---|
| 1 | Environnement et dépendances | **Fait** | `venv/`, `requirements.txt`; PyTorch 2.11.0+cu128, GPU détecté et calcul CUDA exécuté. |
| 2 | Source/nettoyage/échantillonnage | **Fait** | `data_marc/`; 61 974 avis réels nettoyés (47 193 électronique, 14 781 mode), 48 586 produits. |
| 3 | Guide/protocole | **Fait** | `GUIDE_ANNOTATION.md`, `ANNOTATION_WORKFLOW.md`; pas de Label Studio dans le flux final. |
| 4 | 1 000 annotations | **Fait** | Export Humain B vérifié sur 1 000 IDs/textes. |
| 5 | Accord κ | **Fait avec réserve de provenance** | 200 tâches communes ; κ aspect-polarité 0,976, présence macro 0,989, accord exact des spans 0,355. Rapport `data_marc/kappa_report.json`. |
| 6 | BIO | **Fait** | `data_marc/absa_bio_annotateur_b.jsonl`; 7 chevauchements documentés/segmentés pour BIO. |
| 7 | Train/dev/test par domaine | **Fait** | Dans les 1 000 annotations : électronique 348/76/76, mode 353/76/71. Pas de produits partagés entre splits. |
| 8 | Baseline TF-IDF + LR | **Fait, 3 graines** | `results/baseline/`; scores moyens dans `results/comparison_3seeds.csv`. |
| 9 | Pipeline CamemBERT | **Fait, 3 graines** | Aspect BIO puis classification de polarité de chaque mention ; `results/pipeline/`. |
| 10 | CamemBERT joint BIO | **Fait, 3 graines** | `train_joint.py`; `results/joint/`. Sélection d’époque sur dev. |
| 11 | Comparaison pipeline/joint | **Fait** | 3 graines, quatre configurations source→cible, même macro-F1 par avis ; CSV comparatif disponible. |
| 12 | Chute/transfert A→B et B→A | **Fait** | Mesuré pour TF-IDF, pipeline et modèle joint ; moyennes dans `results/transfer_drops_3seeds.csv`. |
| 13 | Réduction de la chute | **Technique essayée, pas d’amélioration** | DAPT MLM sur 1 500 avis non annotés cible, seed 42 : baisse dans les deux transferts. Pseudo-labeling exploré avec seuil .75 : 0 candidat retenu, aucun label incertain ajouté. Voir `results/adaptation_ablation.csv`; pseudo-labeling à seuil .75 n’a rien ajouté au train et son script secondaire a été retiré au nettoyage. |
| 14 | Ironie/aspects implicites | **Analysé avec faible support ironie** | Les annotations B ont 2 avis test marqués ironiques (1 par domaine), 61 test avec négation et 120 avec aspect implicite. Ablation synthétique train-only à une graine : macro-F1 électronique .494→.601, transfert vers mode .498→.504. Pas de conclusion statistique sur ironie ; labels synthétiques non validés manuellement. |
| 15 | F1, confusion, bootstrap | **Fait** | 40 rapports dans `results/evaluation/`, macro-F1/F1 classe, matrices binaires par label, bootstrap 1 000 réplications. |
| 16 | Analyse erreurs | **Fait** | 40 analyses de sous-groupes dans `results/analysis/`, erreurs par avis et flags. Petit support ironie signalé. |
| 17 | Agrégation par produit | **Fait** | Quatre fichiers seed 42 du pipeline dans `results/product_aggregation_*.jsonl`. |
| 18 | Dashboard Streamlit | **Retiré du périmètre final** | Complément facultatif de la liste initiale ; non demandé par le cadre du cours. Nettoyé à la demande de l’utilisateur. |
| 19 | Notebook de remise | **Version canonique remplacée et validée** | `notebooks/absa_fr_adaptation.ipynb` contient le nouveau notebook, son introduction corrigée et le code CamemBERT/DAPT. Cellule ROOT et nouvelles cellules du bloc modèles exécutées seulement ; `RUN_TRAINING=False`, aucun réentraînement. Un seul notebook est conservé. |
| 20 | Article ≤7 pages | **À rédiger ensuite** | Volontairement non commencé, selon la demande de l’utilisateur. |

## Résultats principaux

Macro-F1 par avis, moyenne ± écart-type sur trois graines :

| Modèle | Source→cible | Macro-F1 |
|---|---|---:|
| TF-IDF + LR | électronique→électronique | 0,298 ± 0,000 |
| TF-IDF + LR | électronique→mode | 0,315 ± 0,000 |
| TF-IDF + LR | mode→électronique | 0,281 ± 0,000 |
| TF-IDF + LR | mode→mode | 0,386 ± 0,000 |
| CamemBERT joint | électronique→électronique | 0,260 ± 0,042 |
| CamemBERT joint | électronique→mode | 0,265 ± 0,067 |
| CamemBERT joint | mode→électronique | 0,349 ± 0,001 |
| CamemBERT joint | mode→mode | 0,369 ± 0,005 |
| CamemBERT pipeline | électronique→électronique | 0,529 ± 0,034 |
| CamemBERT pipeline | électronique→mode | 0,526 ± 0,025 |
| CamemBERT pipeline | mode→électronique | 0,578 ± 0,025 |
| CamemBERT pipeline | mode→mode | 0,542 ± 0,046 |

La pipeline est meilleure que la baseline dans les quatre configurations. La baisse moyenne pipeline est faible : électronique→mode 0,003 ; mode→électronique correspond à un gain de 0,035. DAPT seed 42 n’a pas amélioré les scores : électronique→mode Δ −0,067 ; mode→électronique Δ −0,010. Le pseudo-labeling à seuil .75 n’a fourni aucun candidat cible suffisamment confiant.

## Fichiers et sorties importants

- Notebook unique : `notebooks/absa_fr_adaptation.ipynb`.
- Scripts entraînement : `train_baseline.py`, `train_joint.py`, `train_pipeline.py`, `train_dapt.py`.
- Évaluation/analyse : `evaluation.py`, `evaluate_all.py`, `error_analysis_all.py`, `summarize_experiments.py`, `summarize_adaptation.py`, `summarize_irony_ablation.py`.
- Agrégation produit : `aggregate_products.py`.
- Résultats tabulaires : `results/comparison_3seeds.csv`, `results/classwise_f1_3seeds.csv`, `results/transfer_drops_3seeds.csv`, `results/adaptation_ablation.csv`, `results/synthetic_irony_ablation.csv`.
- Données source et annotations : `data_marc/SOURCE.md`, exports et BIO sous `data_marc/`.

## Limites et points à signaler avant article

1. L’ironie réelle est trop rare dans le test (2 avis). L’ablation synthétique est faite sur une graine et les labels attendus ne sont pas validés à la main ; la présenter comme exploratoire.
2. DAPT a été testé, mais a détérioré le résultat dans les deux essais. Ne pas présenter la technique comme une amélioration obtenue.
3. Pseudo-labeling a été refusé pour l’entraînement car aucun candidat ne passait le seuil de confiance fixé.
4. Le κ des labels catégoriels est élevé mais l’accord exact des spans est nettement plus bas ; signaler l’unité de mesure et l’aide modèle apportée lors de la complétion de l’annotation A.
5. Notebook validé et sorties présentes, mais exécution nbconvert/kernel bloquée dans l’environnement Codex. Refaire une exécution réelle dans Jupyter ou Colab avant soumission.
6. Vérifier licence du miroir et anonymiser les éventuelles données personnelles présentes dans le texte avant de partager/publication.

## Prochaine action

Aucune autre précision n’est requise pour le travail informatique. L’étape de développement est terminée avant l’article. Avant de rédiger celui-ci, l’utilisateur/groupe pourra valider les 100 labels synthétiques et exécuter le notebook dans Jupyter/Colab. Ne pas rédiger l’article sans nouvelle demande.

## Journal — 2026-11-25

- Mise à jour du venv pour CUDA 12.8 sur RTX A500 ; calcul GPU vérifié.
- Modèles joint et pipeline entraînés/évalués sur 3 graines, 4 transferts chacun ; rapport comparatif consolidé.
- DAPT MLM évalué dans les deux transferts ; résultat négatif consigné. Pseudo-labeling : zéro candidat au seuil .75, aucun label peu fiable ajouté.
- Ablation de 100 textes synthétiques dans le train du classifieur pipeline, test réel conservé ; résultats séparés et réserve d’annotation écrits.
- Bootstrap, matrices par classe, analyses de sous-groupes et agrégations produit préparés. Le dashboard, `app.py`, `pseudo_label.py` et le script d’analyse unitaire redondant ont été supprimés comme compléments non requis.
- Notebook unique étendu initialement à 32 cellules, exécution séquentielle enregistrée, sorties et validation nbformat présentes. Tentative nbconvert interrompue car le kernel restait bloqué au démarrage.

## Journal — 2026-11-29

- Le notebook ajouté `absa_fr_adaptation_complet.ipynb` a été examiné. Sa seule différence fonctionnelle était un bloc de cellules contenant des copies exactes des scripts d’entraînement racine et un lanceur désactivé (`RUN_TRAINING = False`).
- Les cellules ajoutées ont été exécutées séquentiellement après la cellule définissant `ROOT`, sans relancer d’entraînement. Les scripts temporaires générés ont été supprimés après vérification qu’ils étaient identiques aux scripts racine.
- Le contenu utile a été intégré au notebook canonique `notebooks/absa_fr_adaptation.ipynb` : une section résume les scripts source. Le doublon `absa_fr_adaptation_complet.ipynb` a été retiré ; il reste un notebook. Structure nbformat validée sans réexécuter toutes les cellules.
- Nouveau notebook utilisateur avec introduction actualisée et implémentation CamemBERT/DAPT : cellule ROOT et cellules de code ajoutées dans le bloc exécutées seulement ; `RUN_TRAINING=False` vérifié avant lancement. Sorties enregistrées. Son contenu a remplacé le notebook canonique et le fichier séparé a été retiré ; un notebook unique de 45 cellules est conservé et validé nbformat.
- Article final non rédigé ; notes préparatoires créées dans `CONTENU_ARTICLE.md` à la demande de l’utilisateur.
- Nettoyage : retrait de `app.py`, Streamlit et de sa dépendance, du script pseudo-labeling non retenu, du statut vide correspondant, du script d’analyse unitaire redondant, des checkpoints/poids (environ 10,28 Go), des journaux d’exécution, modèles joblib et CSV secondaires redondants. Scripts nécessaires, données, annotations, prédictions, métriques, analyses d’erreurs et agrégation produit conservés.
- `CONTENU_ARTICLE.md` rassemble la provenance, les annotations et κ, la méthode, les résultats 3 seeds, l’adaptation, les ablations, les limites, l’éthique, les références et les vérifications pré-soumission.
