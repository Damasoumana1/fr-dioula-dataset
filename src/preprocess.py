from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from datasets import DatasetDict
from sklearn.model_selection import train_test_split

from .utils import ensure_dir, logger


TRANSLATION_COLUMN_CANDIDATES = [
    ("fr", "dioula"),
    ("fr", "dyula"),
    ("source", "target"),
    ("text", "translation"),
    ("sentence", "translation"),
]


def _extract_translation_fields(row: dict) -> dict:
    if not isinstance(row, dict):
        return {}

    if "translation" in row and isinstance(row["translation"], dict):
        return row["translation"]

    return row


def _find_column_pair(columns: Tuple[str, ...]) -> Tuple[str, str]:
    for source_col, target_col in TRANSLATION_COLUMN_CANDIDATES:
        if source_col in columns and target_col in columns:
            return source_col, target_col

    raise ValueError(
        f"Impossible de déterminer les colonnes source/cible dans {columns}."
    )


def _load_split_as_dataframe(dataset: DatasetDict, split_name: str) -> pd.DataFrame:
    split = dataset[split_name]
    rows = [_extract_translation_fields(row) for row in split]
    df = pd.DataFrame.from_records(rows)
    if df.empty:
        raise ValueError(f"Le split '{split_name}' est vide ou invalide.")

    source_col, target_col = _find_column_pair(tuple(df.columns))
    df = df[[source_col, target_col]].rename(columns={source_col: "fr", target_col: "dioula"})
    return df


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fr"] = df["fr"].astype(str).str.strip()
    df["dioula"] = df["dioula"].astype(str).str.strip()
    df = df.dropna(subset=["fr", "dioula"]).drop_duplicates().reset_index(drop=True)
    return df


def _build_splits(dfs: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    if "train" in dfs and "validation" in dfs and "test" in dfs:
        return dfs

    base = dfs.get("train")
    if base is None:
        base = dfs["cleaned"]

    if "validation" not in dfs and "test" not in dfs:
        train, rest = train_test_split(base, test_size=0.2, random_state=42)
        validation, test = train_test_split(rest, test_size=0.5, random_state=42)
        dfs["train"], dfs["validation"], dfs["test"] = train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)
    elif "validation" not in dfs:
        train, validation = train_test_split(base, test_size=0.1, random_state=42)
        dfs["train"], dfs["validation"] = train.reset_index(drop=True), validation.reset_index(drop=True)
    elif "test" not in dfs:
        train, test = train_test_split(base, test_size=0.1, random_state=42)
        dfs["train"], dfs["test"] = train.reset_index(drop=True), test.reset_index(drop=True)

    return dfs


def preprocess_dataset(dataset: DatasetDict, processed_dir: Path) -> Dict[str, pd.DataFrame]:
    processed_dir = ensure_dir(Path(processed_dir))
    logger.info("Prétraitement du dataset vers %s", processed_dir)

    dfs: Dict[str, pd.DataFrame] = {}
    for split_name in dataset.keys():
        try:
            df = _load_split_as_dataframe(dataset, split_name)
            dfs[split_name] = _clean_dataframe(df)
            logger.info("Split %s: %d lignes", split_name, len(dfs[split_name]))
        except ValueError as ex:
            logger.warning("Ignoré %s : %s", split_name, ex)

    cleaned = pd.concat(dfs.values(), ignore_index=True).drop_duplicates().reset_index(drop=True)
    cleaned = _clean_dataframe(cleaned)
    dfs["cleaned"] = cleaned
    logger.info("Dataset nettoyé total : %d lignes", len(cleaned))

    dfs = _build_splits(dfs)
    return dfs
