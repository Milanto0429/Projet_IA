from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORT_PATH = PROJECT_ROOT / "reports" / "exploration.txt"


def normalize_name(value: object) -> str:
    return str(value).strip().casefold()


def get_name_columns(frame: pd.DataFrame) -> list[tuple[str, str]]:
    name_columns = []
    for column in frame.columns:
        column_name = str(column)
        if column_name.casefold() == "disease":
            name_columns.append((column_name, "maladie"))
        elif column_name.casefold() == "symptom" or re.fullmatch(
            r"symptom_\d+", column_name, re.IGNORECASE
        ):
            name_columns.append((column_name, "symptôme"))
    return name_columns


def find_main_dataset(
    datasets: dict[str, pd.DataFrame],
) -> tuple[str, pd.DataFrame, str, list[str]] | None:
    for filename, frame in datasets.items():
        disease_columns = [
            str(column)
            for column in frame.columns
            if str(column).casefold() == "disease"
        ]
        symptom_columns = [
            str(column)
            for column in frame.columns
            if re.fullmatch(r"symptom_\d+", str(column), re.IGNORECASE)
        ]
        if disease_columns and symptom_columns:
            return filename, frame, disease_columns[0], symptom_columns
    return None


def count_order_independent_duplicates(
    frame: pd.DataFrame, disease_column: str, symptom_columns: list[str]
) -> int:
    row_keys = []
    for _, row in frame.iterrows():
        symptoms = tuple(
            sorted(
                normalize_name(row[column])
                for column in symptom_columns
                if pd.notna(row[column]) and normalize_name(row[column])
            )
        )
        row_keys.append((normalize_name(row[disease_column]), symptoms))
    return int(pd.Series(row_keys).duplicated().sum())


def collect_name_occurrences(
    datasets: dict[str, pd.DataFrame],
) -> tuple[dict[tuple[str, str], set[str]], dict[tuple[str, str], set[str]]]:
    occurrences: dict[tuple[str, str], set[str]] = defaultdict(set)
    whitespace_names: dict[tuple[str, str], set[str]] = defaultdict(set)

    for filename, frame in datasets.items():
        for column, kind in get_name_columns(frame):
            for value in frame[column].dropna().unique():
                raw_name = str(value)
                source = filename
                occurrences[(kind, raw_name)].add(source)
                if raw_name != raw_name.strip():
                    whitespace_names[(kind, raw_name)].add(source)

    return occurrences, whitespace_names


def describe_name_issues(
    occurrences: dict[tuple[str, str], set[str]],
    whitespace_names: dict[tuple[str, str], set[str]],
) -> list[str]:
    lines = ["Noms à vérifier (aucune correction appliquée) :"]

    if whitespace_names:
        lines.append("Espaces en trop au début ou à la fin :")
        for (kind, name), sources in sorted(whitespace_names.items()):
            lines.append(
                f"- {kind} {name!r} dans {', '.join(sorted(sources))}"
            )
    else:
        lines.append("- Aucun espace extérieur superflu détecté.")

    canonical_names: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for (kind, name), sources in occurrences.items():
        clean_name = name.strip()
        canonical = re.sub(r"[\s_]+", "", normalize_name(clean_name))
        canonical_names[(kind, canonical)][clean_name].update(sources)

    format_variants = [
        (kind, variants)
        for (kind, _), variants in canonical_names.items()
        if len(variants) > 1
    ]
    if format_variants:
        lines.append("Variantes de casse, d'espacement ou d'underscore entre fichiers :")
        for kind, variants in sorted(
            format_variants,
            key=lambda item: (item[0], sorted(item[1])[0].casefold()),
        ):
            details = "; ".join(
                f"{name!r} ({', '.join(sorted(sources))})"
                for name, sources in sorted(variants.items())
            )
            lines.append(f"- {kind} : {details}")
    else:
        lines.append("- Aucune variante de format entre fichiers détectée.")

    names_by_kind: dict[str, dict[str, tuple[str, set[str]]]] = defaultdict(dict)
    for (kind, name), sources in occurrences.items():
        canonical = re.sub(r"[\s_]+", "", normalize_name(name))
        names_by_kind[kind].setdefault(canonical, (name.strip(), set()))[1].update(
            sources
        )

    spelling_candidates = []
    for kind, names in names_by_kind.items():
        items = sorted(names.items())
        for index, (left_key, (left_name, left_sources)) in enumerate(items):
            for right_key, (right_name, right_sources) in items[index + 1 :]:
                if left_sources == right_sources:
                    continue
                if SequenceMatcher(None, left_key, right_key).ratio() >= 0.94:
                    spelling_candidates.append(
                        (kind, left_name, left_sources, right_name, right_sources)
                    )

    if spelling_candidates:
        lines.append("Paires de noms proches à vérifier pour une faute de frappe :")
        for kind, left_name, left_sources, right_name, right_sources in sorted(
            spelling_candidates, key=lambda item: (item[0], item[1], item[3])
        ):
            lines.append(
                f"- {kind} : {left_name!r} ({', '.join(sorted(left_sources))}) / "
                f"{right_name!r} ({', '.join(sorted(right_sources))})"
            )
    else:
        lines.append("- Aucune paire proche pouvant signaler une faute détectée.")

    return lines


def build_report() -> str:
    csv_paths = sorted(DATA_DIR.glob("*.csv"))
    datasets = {path.name: pd.read_csv(path) for path in csv_paths}
    lines = ["Exploration des fichiers CSV", "=" * 32, ""]

    for filename, frame in datasets.items():
        lines.append(f"Fichier : {filename}")
        lines.append(f"Dimensions : {frame.shape[0]} lignes x {frame.shape[1]} colonnes")
        lines.append("Colonnes : " + ", ".join(map(str, frame.columns)))
        missing = frame.isna().sum()
        missing = missing[missing > 0]
        if missing.empty:
            lines.append("Valeurs manquantes : aucune")
        else:
            counts = ", ".join(
                f"{column}={count}" for column, count in missing.items()
            )
            lines.append(f"Valeurs manquantes : {counts}")
        lines.append("")

    main_dataset = find_main_dataset(datasets)
    if main_dataset is None:
        lines.extend(
            [
                "Synthèse maladies/symptômes : aucun CSV avec Disease et des colonnes",
                "Symptom_N n'a été trouvé.",
                "",
            ]
        )
    else:
        filename, frame, disease_column, symptom_columns = main_dataset
        diseases = {
            normalize_name(value)
            for value in frame[disease_column].dropna()
            if normalize_name(value)
        }
        symptoms = {
            normalize_name(value)
            for column in symptom_columns
            for value in frame[column].dropna()
            if normalize_name(value)
        }
        duplicates = count_order_independent_duplicates(
            frame, disease_column, symptom_columns
        )
        lines.extend(
            [
                f"Synthèse basée sur {filename} :",
                f"Maladies uniques : {len(diseases)}",
                f"Symptômes uniques : {len(symptoms)}",
                "Lignes dupliquées (même maladie et mêmes symptômes, ordre ignoré) : "
                f"{duplicates} sur {len(frame)}",
                "",
            ]
        )

    occurrences, whitespace_names = collect_name_occurrences(datasets)
    lines.extend(describe_name_issues(occurrences, whitespace_names))
    lines.append("")
    lines.append("Les fichiers CSV d'origine n'ont pas été modifiés.")
    return "\n".join(lines)


def main() -> None:
    report = build_report()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nRésumé enregistré dans : {REPORT_PATH}")


if __name__ == "__main__":
    main()