# Prédiction exploratoire des maladies

Application web académique permettant à un utilisateur de sélectionner ses symptômes et d'obtenir les trois maladies les plus probables selon un modèle de classification entraîné sur des données structurées.

Cette application est une aide à l'exploration uniquement. Elle ne remplace pas une consultation médicale, ne fournit pas de diagnostic et ne doit pas être utilisée pour décider seul d'un traitement ou d'une urgence.

**Application en ligne :** https://prediction-maladies.streamlit.app/

## Aperçu des fonctionnalités

- Recherche et sélection de symptômes en français.
- Affichage des symptômes choisis sous forme d'étiquettes.
- Indicateur indiquant le nombre de symptômes sélectionnés.
- Alerte médicale immédiate pour les symptômes d'urgence : douleur thoracique, difficulté à respirer et coma.
- Vérification des saisies avant prédiction.
- Classement des trois maladies les plus probables.
- Affichage de la confiance relative sous forme de pourcentage et de barre de progression.
- Description médicale traduite en français pour chaque maladie.
- Affichage de précautions traduites et vérifiées.
- Masquage des textes non vérifiés ou incomplets avec mention explicite.
- Possibilité d'effacer la sélection et de lancer une nouvelle analyse.
- Conservation des résultats tant que la sélection de symptômes ne change pas.
- Interface adaptée aux ordinateurs, tablettes et téléphones.

## Principe de fonctionnement

1. L'utilisateur sélectionne un ou plusieurs symptômes dans l'interface Streamlit.
2. Les libellés français sont associés à leurs noms techniques anglais.
3. Une ligne binaire est créée : `1` indique que le symptôme est présent, `0` qu'il est absent.
4. Le modèle principal ou le modèle optimisé pour les symptômes incomplets produit des probabilités.
5. Les trois classes ayant les probabilités les plus élevées sont retournées.
6. Le nom anglais est traduit en français.
7. La description et les précautions correspondantes sont récupérées depuis les fichiers validés.

## Modèles de prédiction

### Modèle principal

Le modèle principal utilise les colonnes binaires correspondant aux 131 symptômes disponibles. `src/train.py` compare trois algorithmes :

- `BernoulliNB` ;
- `RandomForestClassifier` ;
- `LogisticRegression`.

La sélection repose sur une validation croisée stratifiée avec la mesure F1 macro. Le meilleur modèle est ensuite évalué sur un jeu de test représentant 20 % des données. L'artefact entraîné est enregistré dans `models/model.joblib` avec :

- le modèle scikit-learn ;
- la liste ordonnée des symptômes ;
- le nom du modèle ;
- les scores de validation croisée et de test.

### Modèle pour symptômes partiels

L'application peut recevoir entre deux et cinq symptômes. Pour améliorer les prédictions dans ce cas, `src/train_partial.py` crée des profils artificiels en conservant seulement une partie des symptômes présents.

Le modèle partiel est utilisé uniquement lorsque :

- deux à cinq symptômes sont sélectionnés ;
- son score de validation croisée est strictement supérieur au score du modèle complet sur le même protocole.

Les données d'entraînement augmentées sont générées uniquement à partir de l'échantillon d'entraînement de chaque pli afin d'éviter une contamination du jeu de validation.

L'artefact correspondant est enregistré dans `models/model_partial.joblib`.

## Données

Le projet contient plusieurs jeux CSV dans `data/` :

- `dataset.csv` : données principales avec les maladies et leurs symptômes.
- `clean_dataset.csv` : jeu préparé avec une matrice de valeurs binaires.
- `Symptom-severity.csv` : gravité des symptômes.
- `symptom_Description.csv` : descriptions médicales anglaises.
- `symptom_precaution.csv` : précautions anglaises.
- `traductions_fr.csv` : traduction française des symptômes et maladies.
- `descriptions_precautions_fr.csv` : descriptions et précautions françaises associées à un état de vérification.

Le jeu principal contient 41 maladies et 131 symptômes. Après préparation, il est transformé en profils binaires distincts. `src/prepare.py` normalise les noms, crée une colonne pour chaque symptôme, remplace les valeurs absentes par `0`, supprime les doublons et vérifie que toutes les caractéristiques valent uniquement `0` ou `1`.

## Résultats techniques

Les résultats détaillés, les procédures d'évaluation et les tableaux comparatifs sont disponibles dans `reports/rapport_technique.md`.

Principaux points :

- le jeu préparé contient 304 profils distincts ;
- les trois modèles sont comparés avec F1 macro ;
- les performances élevées ne garantissent pas une validité clinique ;
- les prédictions partielles sont évaluées en Top 1 et Top 3 ;
- les données sont limitées et ne constituent pas un jeu médical indépendant et représentatif.

Ces limites doivent être prises en compte avant toute interprétation médicale.

## Technologies utilisées

- **Python** : langage principal.
- **Streamlit** : interface web interactive.
- **Pandas** : lecture, transformation et validation des données.
- **NumPy** : structures numériques utilisées par les bibliothèques scientifiques.
- **scikit-learn** : entraînement, validation croisée et classification.
- **Joblib** : sérialisation et chargement des modèles entraînés.
- **Pytest** : tests unitaires et tests d'interface Streamlit.
- **GitHub** : gestion du code source et livraison continue.
- **Streamlit Community Cloud** : hébergement public gratuit.

## Architecture du projet

```text
prediction-maladies/
├── app.py                         # Interface Streamlit
├── requirements.txt               # Dépendances Python épinglées
├── data/                          # Jeux de données sources et préparés
├── models/                        # Modèles complets et modèles partiels
├── reports/
│   ├── exploration.txt            # Rapport d'exploration des CSV
│   └── rapport_technique.md       # Méthode et résultats techniques
├── src/
│   ├── explore.py                 # Exploration des données
│   ├── prepare.py                 # Nettoyage et matrice binaire
│   ├── train.py                   # Entraînement du modèle complet
│   ├── train_partial.py           # Entraînement du modèle partiel
│   ├── predict.py                 # Chargement des modèles et prédiction
│   └── medical_texts.py           # Affichage sécurisé des textes français
└── tests/                         # Tests pytest
```

## Installation locale

### Prérequis

- Windows, Linux ou macOS.
- Python compatible avec les versions indiquées dans `requirements.txt`.
- Git recommandé pour cloner le dépôt.

### 1. Cloner le dépôt

```powershell
git clone https://github.com/Milanto0429/Projet_IA.git
cd Projet_IA
```

### 2. Créer un environnement virtuel

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dans CMD :

```cmd
.venv\Scripts\activate.bat
```

### 3. Explorer et préparer les données

```powershell
python src\explore.py
python src\prepare.py
```

Ces commandes créent `reports/exploration.txt` et `data/clean_dataset.csv`.

### 4. Réentraîner les modèles

```powershell
python src\train.py
python -m src.train_partial
```

Les scripts créent les fichiers suivants :

- `models/model.joblib` ;
- `models/model_partial.joblib`.

### 5. Exécuter les tests

```powershell
python -m pytest -q
```

Les tests vérifient les prédictions, le modèle partiel, les traductions, les textes médicaux et l'affichage Streamlit.

### 6. Lancer l'application

```powershell
streamlit run app.py
```

Puis ouvrir l'adresse affichée par Streamlit, généralement `http://localhost:8501`.

Pour quitter l'environnement virtuel :

```powershell
deactivate
```

## Déploiement Streamlit Community Cloud

L'application publique est accessible à :

https://prediction-maladies.streamlit.app/

### Configuration utilisée

- compte GitHub : `Milanto0429` ;
- dépôt : `Milanto0429/Projet_IA` ;
- branche : `main` ;
- fichier principal : `app.py` ;
- Python configuré : `3.14` ;
- domaine : `prediction-maladies.streamlit.app`.

Les deux artefacts `.joblib` sont suivis par Git afin que le serveur puisse les charger sans réentraînement. Le dépôt doit rester accessible à Streamlit et ne doit pas contenir de secrets nécessaires au fonctionnement de l'application.

Après chaque commit poussé sur `main`, Streamlit peut redéployer automatiquement une nouvelle version.

## Déploiement depuis zéro

1. Publier le projet dans un dépôt GitHub public.
2. Ouvrir https://share.streamlit.io/.
3. Se connecter avec GitHub.
4. Cliquer sur **Create app** puis **Deploy from repo**.
5. Sélectionner le dépôt et la branche `main`.
6. Choisir `app.py` comme fichier principal.
7. Ajouter éventuellement un nom de domaine disponible.
8. Sélectionner Python `3.14` dans **Advanced settings**.
9. Cliquer sur **Deploy**.
10. Attendre la fin de l'installation des dépendances et partager l'URL `.streamlit.app`.

Aucun secret n'est nécessaire pour cette application.

## Vérifications avant une mise en ligne

Avant un nouveau déploiement :

- exécuter `python -m pytest -q` ;
- vérifier que les modèles sont présents dans `models/` ;
- vérifier que `requirements.txt` contient les versions compatibles ;
- vérifier que tous les fichiers CSV nécessaires sont présents ;
- vérifier que les sources traduites sont non ambiguës ;
- confirmer que les textes marqués pour vérification ne sont pas affichés à tort ;
- tester une sélection normale, une sélection partielle et les symptômes d'urgence ;
- consulter les journaux Streamlit en cas d'erreur au démarrage.

## Limites importantes

- Les données ne sont pas issues d'un suivi clinique indépendant.
- Les scores élevés peuvent provenir de profils similaires entre les données d'entraînement et de test.
- Les prédictions ne représentent pas une certitude médicale.
- Certains noms ou graphies du jeu source peuvent contenir des erreurs.
- Les textes peuvent être incomplets ou en attente de vérification.
- Une personne présentant des symptômes graves doit consulter immédiatement les services sanitaires locaux.

## Améliorations possibles

- ajouter des données médicales validées provenant de sources indépendantes ;
- recueillir des données réelles avec consentement et anonymisation ;
- ajouter une validation externe par des professionnels de santé ;
- conserver les probabilités avec calibration ;
- présenter des incertitudes et des intervalles de confiance ;
- améliorer la recherche des symptômes avec une correction orthographique ;
- ajouter plusieurs langues ;
- ajouter des tests end-to-end dans le navigateur ;
- instrumenter la surveillance des erreurs et des performances ;
- remplacer les résultats purement académiques par un modèle validé avant toute utilisation réelle.

## Licence et usage

Ce projet est fourni à des fins pédagogiques. Son utilisation commerciale ou clinique n'est pas autorisée sans validation médicale, juridique et scientifique appropriée.