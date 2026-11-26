# Notes de rédaction — article ABSA français avec adaptation de domaine

> Document de préparation, pas l’article final. Les chiffres ci-dessous proviennent des sorties actuellement présentes dans `results/` et des métadonnées du corpus. L’article demandé par le cours est limité à 7 pages. Avant soumission, réexécuter le notebook complet et vérifier les références/licences.

## 1. Problème et objectifs

L’analyse de sentiment par aspect (ABSA) identifie les aspects évoqués dans un avis et la polarité associée à chacun. Un avis peut donc exprimer plusieurs opinions (« livraison rapide mais produit décevant »). Le projet étudie quatre aspects : **PRIX, LIVRAISON, QUALITE, SERVICE**, avec polarités **positive, négative, neutre**.

Question principale : comparer une baseline lexicale, un pipeline CamemBERT (détection d’aspects puis polarité) et un modèle CamemBERT joint par étiquetage de séquence, puis mesurer leur transfert entre les domaines **électronique** et **mode**. Étudier aussi si le pré-entraînement adaptatif de domaine (DAPT) et des exemples synthétiques ciblés améliorent ce transfert.

## 2. Données et provenance

- Corpus : **Multilingual Amazon Reviews Corpus (MARC), configuration française**, chargé depuis le miroir Hugging Face `goosmanlei/amazon_reviews_multi`, révision `a7b1fa9703f1f930d5c8e1a65c5d2774aaab0c85`. La provenance et les filtres sont détaillés dans [`data_marc/SOURCE.md`](data_marc/SOURCE.md).
- Après filtres de longueur, langue, déduplication et catégories : **61 974 avis** (47 193 électronique, 14 781 mode), 48 586 produits. L’échantillon annoté contient **1 200 avis**, 600 par domaine. Par domaine : 420 train, 90 dev, 90 test avant exclusion du sous-ensemble de double annotation / détails de conversion.
- Répartition des avis annotés effectivement utilisée par les modèles, d’après les prédictions : **électronique 348/76/76** et **mode 353/76/71** (train/dev/test). Le split est groupé par `product_id` afin d’éviter qu’un produit apparaisse dans plusieurs partitions.
- Annotation ABSA au format BIO : les spans portent à la fois l’aspect et la polarité. Aspects absents : aucune étiquette d’aspect. Les annotations comprennent aussi des indicateurs auxiliaires ironie, négation et aspect implicite.
- Notes en étoiles disponibles dans le corpus, mais elles ne servent pas de labels ABSA.
- Prétraitement de texte : titre et corps combinés, identifiants d’avis et de produit conservés pour les analyses, identifiant de reviewer non exporté.

## 3. Annotation et accord

200 avis ont été annotés en commun par deux annotateurs humains. Le fichier [`data_marc/kappa_report.json`](data_marc/kappa_report.json) donne :

| Mesure | Valeur |
|---|---:|
| Kappa macro de présence d’aspect | 0,9895 |
| Kappa aspect-polarité global | 0,9760 |
| Kappa de polarité conditionnelle | 0,9839 |
| Accord exact sur l’ensemble des spans | 0,355 |
| Kappa ironie | 0,7976 |
| Kappa aspect implicite | 0,4186 |
| Kappa négation | 0,9033 |

L’accord sur la classe aspect-polarité est élevé, mais l’accord exact sur les frontières de spans est nettement plus faible. Les étiquettes d’ironie et d’aspect implicite sont donc fragiles et doivent être présentées avec prudence. Les annotations ne doivent pas être décrites comme une vérité parfaite. Le rapport est dans `data_marc/kappa_report.json`; les sources originales et les corrections sont conservées dans `data_marc/`.

## 4. Méthodes

1. **Baseline TF-IDF + régression logistique** : représentation lexicale et classifieurs one-vs-rest pour les classes aspect-polarité. Même partition et même métrique que les modèles avancés.
2. **CamemBERT pipeline** : modèle de séquence pour détecter les aspects, puis classifieur de polarité sur les segments détectés.
3. **CamemBERT joint** : étiquetage de séquence BIO où les étiquettes encodent aspect et polarité simultanément.
4. **Adaptation de domaine** : entraînement et test croisés électronique→mode et mode→électronique, ainsi que les références in-domain. Les expériences principales sont répétées avec les graines 42, 43 et 44.
5. **DAPT exploratoire** : pré-entraînement MLM sur 1 500 avis non étiquetés du domaine cible, une époque, séquence max 128, batch 4, seed 42. Les poids sont supprimés pour alléger le dépôt, mais les métriques ABSA et les paramètres sont conservés.
6. **Ablation d’ironie synthétique** : 100 exemples synthétiques ajoutés au train pour la polarité. Ils sont séparés des tests naturels et leur effet n’est exploratoire : pas de validation humaine indépendante et seulement un cas ironique naturel dans chaque test de domaine.

Les poids de modèles ont été retirés après les expériences pour réduire le projet d’environ **10,28 Go**. Scripts, prédictions, rapports et métriques restent présents. Pour reproduire les modèles, réexécuter les scripts d’entraînement.

## 5. Protocole d’évaluation

- Métrique principale : **macro-F1 sur les 12 classes aspect-polarité** (4 aspects × 3 polarités), calculée par avis.
- Résultats principaux : moyenne et écart-type sur trois graines pour les expériences baseline, pipeline et joint.
- Évaluation supplémentaire : F1 par aspect, matrice de confusion, analyse par sous-groupe et bootstrap à 1 000 réplications pour les rapports d’évaluation sauvegardés.
- Pour l’article, préciser que les tailles de test sont modestes (76 avis électronique, 71 mode) et qu’une moyenne sur trois graines ne compense pas l’incertitude liée au petit échantillon.

## 6. Résultats principaux

Macro-F1 moyen ± écart-type. Ligne = domaine d’entraînement → domaine de test.

| Modèle | Électronique→électronique | Électronique→mode | Mode→électronique | Mode→mode |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0,298 ± 0,000 | 0,315 ± 0,000 | 0,281 ± 0,000 | 0,386 ± 0,000 |
| CamemBERT joint | 0,260 ± 0,042 | 0,265 ± 0,067 | 0,349 ± 0,001 | 0,369 ± 0,005 |
| CamemBERT pipeline | **0,529 ± 0,034** | **0,526 ± 0,025** | **0,578 ± 0,025** | **0,542 ± 0,046** |

Le pipeline est le meilleur modèle dans les quatre configurations. Il dépasse la baseline de façon marquée. Le modèle joint ne dépasse pas TF-IDF en in-domain électronique et est légèrement inférieur à TF-IDF en in-domain mode. Ce résultat doit être discuté comme une limite de l’implémentation/données, pas dissimulé.

F1 micro par aspect du pipeline, moyenne ± écart-type sur trois graines, en agrégeant les polarités d’un aspect :

| Train→test | PRIX | LIVRAISON | QUALITE | SERVICE |
|---|---:|---:|---:|---:|
| Électronique→électronique | 0,926 ± 0,067 | 0,751 ± 0,010 | 0,860 ± 0,011 | 0,408 ± 0,054 |
| Électronique→mode | 0,857 ± 0,015 | 0,801 ± 0,108 | 0,865 ± 0,019 | 0,383 ± 0,126 |
| Mode→électronique | 0,886 ± 0,039 | 0,776 ± 0,068 | 0,870 ± 0,001 | 0,619 ± 0,087 |
| Mode→mode | 0,832 ± 0,028 | 0,787 ± 0,035 | 0,902 ± 0,025 | 0,350 ± 0,044 |

SERVICE est le point faible récurrent, avec peu d’exemples annotés (notamment 19 occurrences dans les 200 avis doublement annotés). Les F1 élevés sur certains aspects peuvent être sensibles à la taille du test et au déséquilibre des classes.

## 7. Adaptation de domaine et ablations

La différence « in-domain moins transfert » varie selon la direction et le modèle ; le transfert n’entraîne donc pas une chute uniforme. Résumé à partir des agrégats disponibles :

| Modèle | Entraîné électronique : perte (E→E − E→M) | Entraîné mode : perte (M→M − M→E) |
|---|---:|---:|
| TF-IDF + LR | −0,017 (gain en transfert) | +0,104 |
| CamemBERT joint | −0,005 (gain en transfert) | +0,020 |
| CamemBERT pipeline | +0,003 | −0,035 (gain en transfert) |

**DAPT (seed 42, une seule exécution par direction)** :

| Direction | Sans DAPT | Avec DAPT | Δ |
|---|---:|---:|---:|
| Électronique→mode | 0,342 | 0,275 | −0,067 |
| Mode→électronique | 0,350 | 0,340 | −0,010 |

Le DAPT testé n’améliore pas les résultats. Il s’agit d’une ablation limitée à une seed et à un réglage ; ne pas conclure que le DAPT est généralement inefficace.

**Ajout de 100 exemples synthétiques d’ironie au train** (pipeline, seed 42) :

| Domaine cible | Réel seul | Avec synthétiques | Δ macro-F1 | Ironies naturelles dans test |
|---|---:|---:|---:|---:|
| Électronique | 0,494 | 0,601 | +0,107 | 1 |
| Mode | 0,498 | 0,504 | +0,007 | 1 |

Cette comparaison est exploratoire : une seed, très peu d’ironie naturelle en test et exemples synthétiques non validés indépendamment. Le gain électronique ne permet pas d’affirmer une amélioration robuste de la détection de l’ironie. Les exemples synthétiques doivent rester séparés dans les tableaux et ne jamais être présentés comme des données Amazon.

Le filtrage pseudo-label avec seuil 0,75 n’a accepté aucun exemple ; aucun pseudo-label n’a été injecté dans l’entraînement.

## 8. Analyse d’erreurs et limites

- Les rapports d’évaluation et d’erreurs par seed/modèle sont dans `results/evaluation/` et `results/analysis/`.
- Les indicateurs ironie/aspect implicite/négation sont peu fiables dans certains cas (kappa aspect implicite 0,419). L’ironie naturelle est trop rare pour une mesure solide.
- Exemple à commenter : un avis qui loue la charge rapide puis indique que l’appareil ne fonctionne plus ; la polarité/portée de la négation peut inverser l’interprétation de QUALITE.
- Exemple à commenter : un contraste élogieux suivi d’une panne (« super … mais … cassé ») est un cas difficile multi-aspect, pas automatiquement de l’ironie.
- Dans les résultats seed 42 électronique→électronique : macro-F1 0,494, IC bootstrap 95 % [0,420 ; 0,544]. F1 par aspect : PRIX 0,852 (support 27), LIVRAISON 0,745 (20), QUALITE 0,858 (101), SERVICE 0,375 (12). Ces chiffres sont une exécution particulière, à distinguer de la moyenne 3 seeds.
- Principales limites : annotations spans à accord exact modéré ; faible volume d’annotations (1 000 avis) au regard du corpus ; classes/aspects déséquilibrés ; tests réduits ; faible nombre d’exemples d’ironie ; modèle joint en retrait ; DAPT peu exploré ; miroir communautaire du corpus à signaler.

## 9. Agrégation par produit

Le script `aggregate_products.py` agrège les prédictions pipeline (seed 42) au niveau produit. Les exports `results/product_aggregation_*.jsonl` sont des sorties d’analyse, pas une évaluation indépendante. Dans l’article, décrire la règle d’agrégation exacte après vérification du script et donner un exemple synthétique/anonymisé ou des statistiques agrégées. Ne pas confondre score produit et vérité terrain produit.

## 10. Éthique et reproductibilité

- Citer la publication MARC et le miroir exact utilisé ; vérifier les conditions d’utilisation avant redistribution.
- Aucun identifiant reviewer n’est exporté. Inspecter les textes pour les données personnelles directement écrites dans les avis et les masquer avant diffusion.
- Les avis reflètent des expériences et biais d’utilisateurs d’Amazon ; résultats non généralisables à tous les consommateurs, produits ou plateformes.
- Indiquer que les labels ABSA sont annotés humainement et rapporter les kappas, les désaccords et les limites d’annotation. Ne pas présenter les labels synthétiques comme annotations humaines.
- Le notebook unique est `notebooks/absa_fr_adaptation.ipynb`. Il doit être exécuté de haut en bas dans l’environnement de remise et toutes les sorties doivent être visibles avant livraison.

## 11. Références à inclure

1. Keung, P., Lu, Y., Szarvas, G., & Smith, N. A. (2020). *The Multilingual Amazon Reviews Corpus*. EMNLP 2020. https://aclanthology.org/2020.emnlp-main.369/
2. Martin, L. et al. (2020). *CamemBERT: a Tasty French Language Model*. ACL 2020. https://aclanthology.org/2020.acl-main.645/
3. Dépôt miroir utilisé : https://huggingface.co/datasets/goosmanlei/amazon_reviews_multi (configuration française et révision décrites dans `data_marc/SOURCE.md`).
4. Ajouter les références méthodologiques correspondant aux modèles ABSA/étiquetage séquentiel, TF-IDF, kappa de Cohen et DAPT si elles sont discutées dans l’état de l’art.

## 12. Fichiers de vérification rapide

- Données/source : `data_marc/SOURCE.md`, `data_marc/reviews_clean.jsonl`, `data_marc/absa_bio_annotateur_b.jsonl`.
- Accord : `data_marc/kappa_report.json` et les fichiers d’annotations/corrections dans `data_marc/`.
- Résultats : `results/comparison_3seeds.csv`, `results/classwise_f1_3seeds.csv`, `results/transfer_drops_3seeds.csv`, `results/adaptation_ablation.csv`, `results/synthetic_irony_ablation.csv`.
- Évaluation/erreurs : dossiers `results/evaluation/` et `results/analysis/`.
- Agrégation : `results/product_aggregation_*.jsonl`.
- Notebook : `notebooks/absa_fr_adaptation.ipynb`.
- Suivi du projet : `Agent.md` et `PLAN_LIVRABLES.md`.

## 13. À vérifier avant de rédiger/soumettre

- [ ] Réexécuter le notebook entier de haut en bas et vérifier sorties, chemins et absence d’erreur.
- [ ] Recalculer la taille effective train/dev/test depuis le fichier d’entraînement réellement consommé par les scripts ; clarifier l’écart entre 1 200 échantillonnés et 1 000 exemples B entraînables.
- [ ] Vérifier la définition exacte de la macro-F1 et du tableau de transfert dans le code d’évaluation.
- [ ] Vérifier l’agrégation par produit et choisir les statistiques effectivement rapportées.
- [ ] Vérifier les références DAPT et d’évaluation, licence/source et anonymisation des extraits.
- [ ] Limiter l’article à 7 pages et distinguer clairement résultats principaux, ablations exploratoires et limitations.
