# Annotation et préparation des labels

## État

L’export Humain B couvre 1 000 avis. L’erreur de copie `annotation_automatique` a été corrigée en `Annoteur Humain B`. L’export A couvre les 200 tâches doubles ; l’utilisateur précise que l’annotation est humaine et que son collègue a complété les champs manquants à l’aide du modèle transmis. La provenance est corrigée en `type_annotation: humaine`. L’interface locale et le script de pré-annotation ont été retirés après réception des exports.

Fichiers principaux :

- `data_marc/annotations_annotateur_b_source.json` : export Humain B, provenance corrigée.
- `data_marc/annotations_annotateur_b_normalisees.json` : export Humain B au format des outils.
- `data_marc/annotations_annotateur_a_source.json` : export A, provenance et type corrigés selon la clarification utilisateur.
- `data_marc/annotations_annotateur_a_kappa.json` et `data_marc/annotations_annotateur_b_kappa.json` : exports normalisés utilisés pour calculer κ, avec spans sources.
- `data_marc/kappa_report.json` : rapport de l’accord sur 200 avis.
- `data_marc/absa_bio_annotateur_b.jsonl` : 1 000 avis convertis en tokens et étiquettes BIO.
- `data_marc/annotation_corrections_chevauchements.json` : segmentation de 7 paires de spans qui se chevauchaient, nécessaire pour BIO. L’accord des spans a été calculé sur les sources non modifiées.

## Kappa de Cohen

Le kappa compare les deux annotations humaines, sur la présence et la polarité de chacun des quatre aspects par avis (`ABSENT`, `POS`, `NEG`, `NEU`, `MULTIPLE`). Le κ aspect-polarité global est **0,976** ; le κ de présence macro est **0,989**. Par aspect, κ aspect-polarité : prix **0,986**, livraison **0,989**, qualité **0,951**, service **0,953**. L’accord exact des ensembles de spans est **0,355**. Pour les indicateurs, κ est **0,798** pour l’ironie, **0,419** pour l’aspect implicite et **0,903** pour la négation.

Ce résultat est un accord entre deux annotateurs humains, pas une mesure de justesse absolue. L’accord exact des spans est une mesure distincte du kappa catégoriel. La pré-annotation par modèle utilisée pour compléter les champs manquants doit être décrite dans les limites et la méthode.

Commande de reproduction :

```powershell
.\venv\Scripts\python.exe annotation_tools.py kappa `
  --annotator-a data_marc/annotations_annotateur_a_kappa.json `
  --annotator-b data_marc/annotations_annotateur_b_kappa.json `
  --output data_marc/kappa_report.json
```

## BIO pour entraînement

La conversion d’entraînement utilise les labels Humain B normalisés :

```powershell
.\venv\Scripts\python.exe annotation_tools.py to-bio `
  --input data_marc/annotations_annotateur_b_normalisees.json `
  --metadata data_marc/to_annotate.jsonl `
  --output data_marc/absa_bio_annotateur_b.jsonl
```

Les avis synthétiques d’ironie restent séparés du test naturel et du κ sur les avis Amazon.
