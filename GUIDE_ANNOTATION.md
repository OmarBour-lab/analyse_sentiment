# Schéma de référence pour l’annotation automatique ABSA

Ce guide fixe le schéma commun des labels automatiques et de la seconde annotation indépendante. Les sorties doivent conserver leur provenance ; les labels automatiques et l’annotation humaine ne doivent pas être confondus.

## Étiquettes

Pour chaque avis, retourner chaque segment contigu qui exprime une opinion sur un aspect, avec son aspect et sa polarité :

- Aspects : `PRIX`, `LIVRAISON`, `QUALITE`, `SERVICE`.
- Polarités : `POS`, `NEG`, `NEU`.
- Indicateurs indépendants : `ironie`, `aspect_implicite`, `negation`.

Les offsets `start` et `end` sont des indices de caractères Python dans le texte original exact, `end` exclusif. Ne pas réécrire le texte du segment.

## Règles de décision

- **Aspect explicite** : annotez le passage qui nomme l’aspect ou le désigne clairement (« livraison rapide », « vendeur réactif »).
- **Aspect implicite** : annotez l’aspect seulement s’il est raisonnablement identifiable (« tient à peine deux jours » → qualité), puis marquez `aspect_implicite`.
- **Polarité neutre** : utilisez `NEU` pour une mention factuelle sans opinion identifiable sur l’aspect. L’absence d’aspect n’est pas une polarité neutre.
- **Négation** : annotez la polarité voulue après négation (« ne fonctionne pas » → qualité négative) et marquez `negation`.
- **Contraste** : annotez séparément les opinions de part et d’autre (« livraison rapide mais produit décevant » → livraison positive, qualité négative). « Mais » ne suffit pas à signaler l’ironie.
- **Ironie** : marquez uniquement si le sens voulu contredit clairement le sens littéral (« Bravo, arrivé cassé »). Une exclamation, une note basse ou un contraste ne suffisent pas.
- **Aucun aspect** : retournez une liste de segments vide si aucun des quatre aspects n’est exprimé.
- **Incertitude** : n’inventez pas de span ou d’aspect. Signalez les cas ambigus dans un champ séparé prévu par le format de sortie.

## Limites méthodologiques

L’accord entre l’annotation automatique et la seconde annotation indépendante permet de calculer un κ humain–modèle, mais pas de vérifier à lui seul quelle sortie est correcte. Les exemples et erreurs doivent être rapportés avec cette limite. Ne pas qualifier les labels automatiques de vérité terrain arbitrée.

## Exemples synthétiques

Conserver les exemples synthétiques séparément des avis Amazon naturels. Ils ne participent pas au test principal ni au kappa sur les avis naturels. Documenter qu’ils sont synthétiques et annotés automatiquement.
