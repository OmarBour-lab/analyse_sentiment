# Provenance — corpus d’essai Amazon Reviews Multi français

## Source

- Nom d’origine : **Multilingual Amazon Reviews Corpus (MARC)**.
- Miroir de fichiers chargé : [`goosmanlei/amazon_reviews_multi`](https://huggingface.co/datasets/goosmanlei/amazon_reviews_multi), configuration `fr`.
- Révision épinglée dans `prepare_data.py` : `a7b1fa9703f1f930d5c8e1a65c5d2774aaab0c85`.
- Le dépôt indique que les fichiers sont un miroir du MARC original, et reprend les conditions d’utilisation de la source. La fiche du registre AWS indique que l’hébergement AWS du corpus est déprécié ; il s’agit donc d’un miroir communautaire, à décrire comme tel.
- Article de référence : Keung, Lu, Szarvas et Smith (2020), [The Multilingual Amazon Reviews Corpus](https://aclanthology.org/2020.emnlp-main.369/).

## Champs utilisés

La configuration française fournit `review_id`, `product_id`, `reviewer_id`, `stars`, `review_body`, `review_title`, `language` et `product_category`. Les sorties du projet conservent l’identifiant d’avis, l’identifiant produit, la catégorie, le texte combiné titre+avis, la note, le domaine attribué et le split source. `reviewer_id` n’est pas exporté.

## Effectifs observés à la préparation

- 210 000 avis dans le miroir français : 200 000 train, 5 000 validation et 5 000 test selon la fiche chargée.
- 202 086 après filtre de longueur (6–150 mots), filtre linguistique approximatif et déduplication.
- 61 974 dans les domaines retenus après filtrage strict par catégorie : 47 193 électronique et 14 781 mode.
- 36 409 produits électroniques et 12 177 produits mode dans ces données nettoyées.
- Catégories électroniques retenues : `electronics`, `wireless`, `pc`, `camera`.
- Catégories mode retenues : `apparel`, `shoes`, `luggage`, `jewelry`, `watch`.
- Échantillon d’annotation : 1 200 avis, 600 par domaine ; chaque domaine comporte 420 train, 90 dev et 90 test.
- Double annotation prévue : 200 tâches.
- Le split d’annotation a été réassigné par produit afin d’éviter qu’un même `product_id` traverse train/dev/test. Les champs `source_split` conservent le split original pour traçabilité.
- Le corpus combiné d’essai contient 61 974 avis issus de la source et 100 lignes synthétiques réservées au train et en attente de validation ; ces synthétiques ne font pas partie des effectifs réels ci-dessus.

## Transformation et réserves

Les domaines sont dérivés de la catégorie produit source, et non de mots-clés, lorsque celle-ci est présente. Les catégories hors des listes retenues sont exclues. Les aspects et polarités ne sont pas fournis par MARC : ils doivent être annotés par le groupe ; la note en étoiles ne sert pas de label ABSA.

La version d’essai active est dans `data_marc/`. Les anciens exports SetFit sous `data/` ont depuis été supprimés ; seuls les fichiers des exemples synthétiques à évaluer y restent. Les effectifs doivent être recalculés si le nettoyage ou les règles de sélection changent.

## Confidentialité et licence

Les identifiants reviewer/product sont anonymisés dans la description du corpus. Le projet n’exporte pas l’identifiant reviewer. Avant publication, vérifier les conditions de la licence/source et inspecter les textes pour des données personnelles éventuellement écrites dans les avis. Ne pas tenter de réidentifier des auteurs ni de relier les textes à des comptes personnels. Citer le miroir et la publication d’origine.
