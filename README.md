# Analyse de sentiment par aspect en français

Projet de TALN sur l’extraction des aspects et de leur polarité dans des avis français, avec une étude du transfert entre les domaines de l’électronique et de la mode.

## Objectifs

Pour chaque avis, le système cherche les aspects **PRIX**, **LIVRAISON**, **QUALITE** et **SERVICE**, puis prédit leur polarité (**positive**, **négative** ou **neutre**). Les expériences comparent une baseline TF-IDF, un pipeline CamemBERT en deux étapes et un modèle CamemBERT joint par étiquetage de séquence.

## Données

Le corpus vient de la configuration française du **Multilingual Amazon Reviews Corpus (MARC)**, chargée depuis le miroir [goosmanlei/amazon_reviews_multi](https://huggingface.co/datasets/goosmanlei/amazon_reviews_multi). Après filtrage, il contient 61 974 avis dans les catégories retenues (47 193 électroniques et 14 781 mode). Un échantillon de 1 200 avis a été constitué pour l’annotation ; 1 000 avis annotés sont utilisés dans le jeu BIO. Les partitions sont groupées par produit.

La source, la révision du miroir, les catégories retenues, les transformations et les réserves sont décrites dans [`data_marc/SOURCE.md`](data_marc/SOURCE.md). Les avis du corpus original ne contiennent pas de labels ABSA : aspects et polarités ont été annotés pour ce projet. Le rapport de kappa sur 200 avis en double annotation est dans [`data_marc/kappa_report.json`](data_marc/kappa_report.json).

## Résultats principaux

Macro-F1 moyen ± écart-type sur trois graines, pour les 12 combinaisons aspect-polarité :

| Modèle | Électronique→électronique | Électronique→mode | Mode→électronique | Mode→mode |
|---|---:|---:|---:|---:|
| TF-IDF + régression logistique | 0,298 ± 0,000 | 0,315 ± 0,000 | 0,281 ± 0,000 | 0,386 ± 0,000 |
| CamemBERT joint | 0,260 ± 0,042 | 0,265 ± 0,067 | 0,349 ± 0,001 | 0,369 ± 0,005 |
| CamemBERT pipeline | **0,529 ± 0,034** | **0,526 ± 0,025** | **0,578 ± 0,025** | **0,542 ± 0,046** |

Le pipeline obtient le meilleur score dans les quatre configurations évaluées. Le DAPT testé n’améliore pas les transferts. L’ablation avec exemples synthétiques d’ironie est exploratoire : elle utilise une seule graine et le test ne contient que deux avis naturels annotés ironiques au total. Les détails, scores par aspect et réserves sont dans [`CONTENU_ARTICLE.md`](CONTENU_ARTICLE.md) et `results/`.

## Notebook et organisation

Le livrable principal est le notebook unique [`notebooks/absa_fr_adaptation.ipynb`](notebooks/absa_fr_adaptation.ipynb). Il présente le corpus, les annotations, les expériences et les résultats. Le notebook doit être exécuté de haut en bas dans Jupyter ou Colab avant la remise finale.

- `data_marc/` : corpus préparé, annotations, guide de provenance et données non annotées utilisées pour l’adaptation.
- `results/` : métriques, prédictions, évaluations, analyses d’erreurs et agrégations par produit.
- `train_*.py`, `evaluation.py`, `evaluate_all.py` : entraînement et évaluation.
- `CONTENU_ARTICLE.md` : notes documentées pour la rédaction de l’article (7 pages maximum).
- `Agent.md` et `PLAN_LIVRABLES.md` : décisions et suivi du projet.

Les checkpoints de modèles, caches, environnements virtuels et journaux locaux sont exclus du dépôt via `.gitignore`. Les scripts permettent de réentraîner les modèles ; les checkpoints ne sont donc pas nécessaires pour consulter les résultats enregistrés.

## Installation

L’environnement utilisé est Python avec PyTorch/CUDA 12.8 et Transformers. Les dépendances sont listées dans [`requirements.txt`](requirements.txt). Pour une installation locale :

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Le fichier des dépendances sélectionne la version PyTorch CUDA 12.8 utilisée pendant les expériences. L’exécution sur CPU ou une autre version de CUDA peut demander d’adapter l’installation de PyTorch.

## Reproductibilité et limites

Les résultats des modèles principaux sont rapportés sur trois graines. Les expériences DAPT et l’ablation d’ironie synthétique ne sont faites que sur une graine et doivent être interprétées comme exploratoires. Le jeu de test est réduit ; les indicateurs d’ironie et d’aspect implicite ont un accord inter-annotateurs plus faible que les labels aspect-polarité. Les poids des modèles ne sont pas versionnés.

Les exemples d’avis proviennent d’Amazon et peuvent refléter les biais de leurs auteurs et de la plateforme. Aucun identifiant de reviewer n’est exporté par le projet. Avant toute redistribution supplémentaire, vérifier les conditions de la source et masquer toute donnée personnelle directement inscrite dans le texte d’un avis.

## Références

- Keung, P., Lu, Y., Szarvas, G. & Smith, N. A. (2020). [The Multilingual Amazon Reviews Corpus](https://aclanthology.org/2020.emnlp-main.369/). EMNLP 2020.
- Martin, L. et al. (2020). [CamemBERT: a Tasty French Language Model](https://aclanthology.org/2020.acl-main.645/). ACL 2020.
- Miroir de données utilisé : [goosmanlei/amazon_reviews_multi](https://huggingface.co/datasets/goosmanlei/amazon_reviews_multi), configuration française ; détails dans [`data_marc/SOURCE.md`](data_marc/SOURCE.md).
