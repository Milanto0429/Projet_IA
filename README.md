# Prediction des maladies

Projet academique d'IA : a partir des symptomes selectionnes, proposer les maladies les plus probables. L'interface affiche les resultats du modele, des descriptions et les precautions source qui ont ete validees. Ce projet ne fournit pas de diagnostic.

## Installation et lancement

Depuis la racine de `prediction-maladies`, dans PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\explore.py
python src\prepare.py
python src\train.py
python -m src.train_partial
python -m pytest -q
streamlit run app.py
```

Dans cmd.exe, remplacez l'activation par `.venv\Scripts\activate.bat`. Pour quitter l'environnement, lancez `deactivate`.

L'exploration ecrit `reports/exploration.txt`. La preparation genere `data/clean_dataset.csv`; les deux entrainements creent les artefacts necessaires dans `models/`. `predict.py` ne choisit le modele partiel pour 2 a 5 symptomes que si son score de validation croisee depasse celui du modele actuel. L'interface est alors disponible a l'adresse indiquee par Streamlit.

## Dossiers

- `data/` : donnees source et fichiers prepares ou traduits.
- `src/` : exploration, preparation, entrainement, prediction et application.
- `models/` : artefacts entraines, generes localement.
- `reports/` : exploration et rapport technique.
- `tests/` : tests pytest et tests d'interface Streamlit.

## Déploiement gratuit

Les deux modèles `.joblib` sont suivis par Git pour que l'application puisse les charger dans le cloud. Les versions de Python et des bibliothèques sont fixées pour garder ces artefacts compatibles.

1. Ouvrez [Streamlit Community Cloud](https://share.streamlit.io) et connectez-le au compte GitHub qui a accès au dépôt.
2. Cliquez sur **Create app**, puis **Yup, I have an app**.
3. Sélectionnez `Milanto0429/Projet_IA`, la branche `main` et le fichier principal `app.py`.
4. Dans **Advanced settings**, choisissez Python `3.14`.
5. Cliquez sur **Deploy**. Une fois le lancement terminé, partagez l'URL `*.streamlit.app` fournie par le service.

Le dépôt est public et l'application sera accessible à toute personne ayant son URL. Aucun secret n'est requis. Les futurs commits poussés sur `main` sont redéployés automatiquement.