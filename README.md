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