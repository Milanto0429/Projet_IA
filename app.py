from html import escape
from pathlib import Path
import warnings

import pandas as pd
import streamlit as st

from src.medical_texts import (
    INFORMATION_NOT_AVAILABLE,
    display_description,
    display_precaution,
    normalize_disease_name,
)
from src.predict import predict


PROJECT_ROOT = Path(__file__).resolve().parent
TRANSLATIONS_PATH = PROJECT_ROOT / "data" / "traductions_fr.csv"
MEDICAL_TEXTS_PATH = PROJECT_ROOT / "data" / "descriptions_precautions_fr.csv"
EMERGENCY_SYMPTOMS = {
    "chest_pain",
    "breathlessness",
    "coma",
}

STYLES = """
<style>
@keyframes fadeUp { from {opacity: 0; transform: translateY(18px);} to {opacity: 1; transform: none;} }
@keyframes grow { from {width: 0;} }
@keyframes gradient { 0%, 100% {background-position: 0% 50%;} 50% {background-position: 100% 50%;} }
@keyframes pulse { 0%, 100% {box-shadow: 0 0 0 0 rgba(220,38,38,.55);} 50% {box-shadow: 0 0 0 10px rgba(220,38,38,0);} }
.hero { padding: 2rem; border-radius: 20px; color: #fff; margin-bottom: 1.2rem;
  background: linear-gradient(120deg, #0f766e, #0369a1, #4338ca); background-size: 220% 220%;
  animation: gradient 10s ease infinite, fadeUp .6s ease both; }
.hero h1 { color: #fff; margin: 0; padding: 0; font-size: 2rem; }
.hero p { margin: .5rem 0 0; opacity: .92; }
.chip { display: inline-block; padding: .3rem .8rem; margin: 0 .35rem .45rem 0; border-radius: 999px;
  background: rgba(14,116,144,.14); border: 1px solid rgba(14,116,144,.4); font-size: .85rem;
  animation: fadeUp .35s ease both; }
.card { padding: 1.1rem 1.25rem; border-radius: 16px; margin: .8rem 0 .4rem;
  border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07);
  animation: fadeUp .6s ease both; transition: transform .2s, box-shadow .2s; }
.card:hover { transform: translateY(-3px); box-shadow: 0 10px 24px rgba(0,0,0,.14); }
.card-head { display: flex; justify-content: space-between; gap: 1rem; font-weight: 700; font-size: 1.08rem; }
.track { height: 10px; border-radius: 999px; background: rgba(128,128,128,.22); margin-top: .7rem; overflow: hidden; }
.fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #14b8a6, #3b82f6);
  animation: grow 1.2s cubic-bezier(.2,.8,.2,1) both; }
.emergency { padding: 1rem 1.2rem; border-radius: 14px; margin: .8rem 0; border: 2px solid #dc2626;
  background: rgba(220,38,38,.12); animation: pulse 1.6s infinite; }
div.stButton > button { border-radius: 12px; transition: transform .15s, box-shadow .15s; }
div.stButton > button:hover:enabled { transform: translateY(-2px); box-shadow: 0 6px 16px rgba(0,0,0,.18); }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
"""


@st.cache_data
def load_translations() -> pd.DataFrame:
    translations = pd.read_csv(TRANSLATIONS_PATH)
    required_columns = {"type", "nom_anglais", "nom_francais"}
    if not required_columns.issubset(translations.columns):
        raise ValueError("Le fichier de traductions ne contient pas les colonnes attendues.")
    return translations


@st.cache_data
def load_medical_texts() -> pd.DataFrame:
    medical_texts = pd.read_csv(MEDICAL_TEXTS_PATH)
    required_columns = {
        "nom_anglais",
        "description_fr",
        "description_a_verifier",
        "description_raison",
        *{
            f"precaution_{index}_{suffix}"
            for index in range(1, 5)
            for suffix in ("fr", "a_verifier", "raison")
        },
    }
    if not required_columns.issubset(medical_texts.columns):
        raise ValueError("Le fichier des descriptions et précautions est incomplet.")
    return medical_texts


def reset_analysis() -> None:
    st.session_state["symptoms"] = []
    st.session_state.pop("analysis", None)


def show_details(disease_texts: dict) -> None:
    description_tab, precautions_tab = st.tabs(["Description", "Précautions"])

    with description_tab:
        st.write(
            display_description(
                disease_texts.get("description_fr"),
                disease_texts.get("description_a_verifier"),
            )
        )
        if disease_texts.get("description_a_verifier") == "oui":
            st.caption("Description masquée en attente de vérification.")

    with precautions_tab:
        hidden_precautions = 0
        for number in range(1, 5):
            precaution = display_precaution(
                disease_texts.get(f"precaution_{number}_fr"),
                disease_texts.get(f"precaution_{number}_a_verifier"),
            )
            if precaution is None:
                hidden_precautions += 1
            elif precaution == INFORMATION_NOT_AVAILABLE:
                st.markdown(f"- Précaution {number} : {precaution}")
            else:
                st.markdown(f"- {precaution}")
        if hidden_precautions:
            st.caption(
                f"{hidden_precautions} précaution(s) masquée(s) en attente "
                "de vérification."
            )


st.set_page_config(
    page_title="Exploration des symptômes",
    page_icon="🩺",
    layout="centered",
)
st.markdown(STYLES, unsafe_allow_html=True)

try:
    translations = load_translations()
    medical_texts = load_medical_texts()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Impossible de charger les données : {error}")
    st.stop()

symptom_translations = translations.loc[translations["type"] == "symptome"]
disease_translations = translations.loc[translations["type"] == "maladie"]
symptom_labels = dict(
    zip(symptom_translations["nom_anglais"], symptom_translations["nom_francais"])
)
disease_labels = dict(
    zip(disease_translations["nom_anglais"], disease_translations["nom_francais"])
)
medical_texts_by_disease = {
    normalize_disease_name(disease): rows.iloc[0].to_dict()
    for disease, rows in medical_texts.groupby("nom_anglais", sort=False)
}
symptom_options = sorted(
    symptom_labels,
    key=lambda symptom: symptom_labels[symptom].casefold(),
)

with st.sidebar:
    st.header("Comment ça marche ?")
    st.markdown(
        "1. Recherchez vos symptômes\n"
        "2. Sélectionnez-en au moins 3 si possible\n"
        "3. Lancez l'analyse\n"
        "4. Consultez les 3 résultats"
    )
    left, right = st.columns(2)
    left.metric("Symptômes", len(symptom_labels))
    right.metric("Maladies", len(disease_labels))

st.markdown(
    '<div class="hero"><h1>🩺 Explorer les symptômes</h1>'
    "<p>Sélectionnez les symptômes observés pour obtenir un classement exploratoire.</p></div>",
    unsafe_allow_html=True,
)

selected_symptoms = st.multiselect(
    "Symptômes",
    options=symptom_options,
    format_func=lambda symptom: symptom_labels[symptom],
    placeholder="Rechercher et sélectionner des symptômes",
    help="La recherche accepte les libellés français des symptômes.",
    key="symptoms",
)
count = len(selected_symptoms)

if selected_symptoms:
    chips = "".join(
        f'<span class="chip">{escape(str(symptom_labels[symptom]))}</span>'
        for symptom in selected_symptoms
    )
    st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)

st.progress(min(count / 3, 1.0), text=f"{count} symptôme(s) sélectionné(s), 3 conseillés")

if EMERGENCY_SYMPTOMS.intersection(selected_symptoms):
    st.markdown(
        '<div class="emergency" role="alert"><strong>🚨 Urgence médicale :</strong> '
        "une douleur thoracique, une difficulté à respirer ou un coma nécessite une aide "
        "urgente. Contactez immédiatement les services d'urgence de votre pays. "
        "N'attendez pas le résultat de cet outil.</div>",
        unsafe_allow_html=True,
    )

if selected_symptoms and count < 3:
    st.warning(
        "Moins de 3 symptômes sont sélectionnés : le classement peut être peu fiable."
    )

analyze_column, reset_column = st.columns([3, 1])
analyze = analyze_column.button("Analyser", type="primary", width="stretch")
reset_column.button(
    "Effacer", on_click=reset_analysis, disabled=not selected_symptoms, width="stretch"
)

if analyze:
    st.session_state.pop("analysis", None)
    if not selected_symptoms:
        st.error("Sélectionnez au moins un symptôme avant de lancer l'analyse.")
    else:
        try:
            with st.spinner("Analyse en cours..."), warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Moins de 3 symptômes fournis.*",
                    category=UserWarning,
                )
                results = predict(selected_symptoms)
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"L'analyse n'a pas pu être effectuée : {error}")
        else:
            st.session_state["analysis"] = (tuple(selected_symptoms), results)

# Les résultats restent affichés tant que la sélection ne change pas.
analysis = st.session_state.get("analysis")
if analysis and analysis[0] == tuple(selected_symptoms):
    st.subheader("Résultats")
    st.caption("Le score représente la confiance relative du modèle, pas une certitude.")
    for rank, (disease, score) in enumerate(analysis[1], start=1):
        label = escape(str(disease_labels.get(disease, disease)))
        delay = (rank - 1) * 0.15
        st.markdown(
            f'<div class="card" style="animation-delay:{delay}s">'
            f'<div class="card-head"><span>{rank}. {label}</span><span>{score:.1%}</span></div>'
            f'<div class="track"><div class="fill" style="width:{score:.1%}"></div></div></div>',
            unsafe_allow_html=True,
        )
        with st.expander("Voir les détails", expanded=rank == 1):
            show_details(
                medical_texts_by_disease.get(normalize_disease_name(disease), {})
            )

st.divider()
st.caption(
    "Outil académique uniquement : il ne fournit pas un diagnostic. "
    "Pour un problème de santé, consultez un professionnel de santé."
)