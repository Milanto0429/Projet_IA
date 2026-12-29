# Rapport technique

## Problème

Le projet explore un classificateur qui classe des maladies à partir de symptômes sélectionnés. Il s'agit d'un projet académique : le classement n'est ni un diagnostic ni une recommandation médicale.

## Données

L'exécution de `src/explore.py` a relevé quatre fichiers sources :

| Fichier | Dimensions observées | Contenu |
|---|---:|---|
| `dataset.csv` | 4 920 lignes x 18 colonnes | Maladie et 17 colonnes de symptômes |
| `Symptom-severity.csv` | 133 lignes x 2 colonnes | Symptôme et poids |
| `symptom_Description.csv` | 41 lignes x 2 colonnes | Maladie et description |
| `symptom_precaution.csv` | 41 lignes x 5 colonnes | Maladie et quatre précautions |

Le jeu principal a 41 maladies et 131 symptômes distincts après normalisation. Les champs symptômes vides sont utilisés comme absence de symptôme. La table des précautions contient deux champs manquants. Les CSV sources n'ont pas été modifiés par la préparation.

## Nettoyage et préparation

`src/prepare.py` met les noms en minuscules, supprime les espaces des symptômes et regroupe les espaces internes des maladies. Il crée une colonne binaire par symptôme et une colonne cible `disease`, puis supprime les lignes identiques après cette transformation.

Lors de l'exécution dans l'environnement neuf, le nombre de lignes est passé de 4 920 à 304. Le fichier préparé contenait 132 colonnes : `disease` et 131 symptômes. La validation après relecture a relevé zéro valeur manquante, zéro doublon et uniquement des valeurs 0/1 pour les symptômes.

## Modèles et protocole

`src/train.py` a séparé les données en entraînement et test avec une répartition stratifiée, `test_size=0.2` et `random_state=42`. Il a comparé BernoulliNB, RandomForest et LogisticRegression sur l'entraînement avec quatre plis stratifiés, puis évalué une seule fois le modèle retenu sur le test.

Pour les prédictions partielles, `src/train_partial.py` a masqué aléatoirement des symptômes en conservant des budgets de 2 à 5 symptômes et cinq masquages par profil admissible. L'augmentation est générée uniquement depuis l'entraînement de chaque pli. La validation compare le Top 1 et le Top 3 sur les mêmes plis et masquages. Le test avant/après réutilise exactement les mêmes masquages. `models/model_partial.joblib` est distinct du modèle complet; `src/predict.py` ne l'utilise que pour 2 à 5 symptômes si son score CV est strictement meilleur que celui du modèle complet mesuré sur le même protocole partiel.

## Résultats exécutés

Comparaison du modèle complet, en validation croisée sur les caractéristiques complètes :

| Modèle | F1 macro moyen | Écart-type |
|---|---:|---:|
| RandomForest | 1,0000 | 0,0000 |
| LogisticRegression | 1,0000 | 0,0000 |
| BernoulliNB | 0,8472 | 0,0343 |

RandomForest a été retenu selon l'ordre de départage en cas d'égalité. Son F1 macro mesuré sur l'unique test était 1,0000.

Comparaison CV sur symptômes partiels, effectuée lors de l'entraînement du modèle partiel :

| Modèle | Top 1 | Top 3 | Score de sélection CV |
|---|---:|---:|---:|
| BernoulliNB | 90,6 % | 98,4 % | 0,9449 |
| RandomForest | 87,9 % | 96,8 % | 0,9237 |
| LogisticRegression | 90,9 % | 98,4 % | 0,9465 |
| Modèle complet, sans augmentation | 70,5 % | 86,1 % | 0,7828 |

Le score de sélection est la moyenne des Top 1 et Top 3, chacun moyenné sur les budgets de 2 à 5 symptômes. LogisticRegression a été retenue par la validation croisée, avec un score supérieur au modèle complet.

Évaluation sur les mêmes patients et masquages du test :

| Symptômes conservés | Masquages évalués | Ancien Top 1 | Nouveau Top 1 | Ancien Top 3 | Nouveau Top 3 |
|---:|---:|---:|---:|---:|---:|
| 2 | 305 | 55,1 % | 75,7 % | 74,8 % | 94,4 % |
| 3 | 305 | 69,5 % | 89,2 % | 86,6 % | 99,0 % |
| 4 | 280 | 80,0 % | 95,4 % | 94,3 % | 100,0 % |
| 5 | 240 | 85,4 % | 96,7 % | 94,6 % | 100,0 % |

Les effectifs et scores ci-dessus sont ceux affichés par les exécutions de `src/train.py` et `src/train_partial.py` dans le nouvel environnement.

## Limites

- Le jeu préparé ne contient que 304 profils distincts pour 41 maladies; l'exécution a relevé entre 5 et 10 profils par maladie. Les scores peuvent donc varier fortement avec de nouvelles données.
- Les masquages partiels répétés proviennent des mêmes patients. Ils ne constituent pas des patients indépendants; le tableau test mesure la robustesse aux symptômes cachés sur cette cohorte, pas la généralisation à une population nouvelle.
- Les scores complets de 1,0000 sont exceptionnellement élevés pour un jeu aussi petit. Ils ne démontrent pas une performance clinique et doivent être validés sur des données indépendantes, représentatives et recueillies dans des conditions réelles.
- Les maladies et symptômes proviennent des libellés du jeu source; certaines graphies sont erronées ou incohérentes. Les noms internes sont normalisés pour le modèle mais ne corrigent pas les erreurs médicales ou la qualité des étiquettes.
- Les descriptions et précautions traduites restent liées au contenu des CSV fournis. Les précautions marquées `oui` sont masquées dans l'application en attendant une vérification; aucun conseil n'est ajouté lorsqu'une valeur manque.

## Reproduction et tests

Le parcours complet a été exécuté dans une copie temporaire sans environnement virtuel ni modèles préexistants : création d'un nouveau `.venv`, installation depuis `requirements.txt`, exploration, préparation, entraînement complet, entraînement partiel et tests pytest. Le résultat observé était `15 passed`.
