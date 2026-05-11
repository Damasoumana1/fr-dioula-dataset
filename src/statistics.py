from pathlib import Path
from typing import Dict, List

import pandas as pd

from .utils import logger


def compute_statistics(df: pd.DataFrame) -> Dict[str, object]:
    stats = {
        "total_sentences": len(df),
        "unique_fr_sentences": int(df["fr"].nunique()),
        "unique_dioula_sentences": int(df["dioula"].nunique()),
        "duplicate_pairs": int(df.duplicated().sum()),
        "avg_fr_tokens": float(df["fr"].astype(str).str.split().str.len().mean()),
        "avg_dioula_tokens": float(df["dioula"].astype(str).str.split().str.len().mean()),
    }
    return stats


def save_statistics(stats: Dict[str, object], output_path: Path) -> None:
    output_path = Path(output_path)
    with output_path.open("w", encoding="utf-8") as fp:
        for key, value in stats.items():
            fp.write(f"{key}: {value}\n")
    logger.info("Rapport de statistiques sauvegardé dans %s", output_path)


def build_vocabulary(df: pd.DataFrame, output_path: Path) -> None:
    tokens = set()
    for column in ["fr", "dioula"]:
        series = df[column].astype(str).str.split()
        tokens.update(series.explode().dropna().unique())

    output_path = Path(output_path)
    with output_path.open("w", encoding="utf-8") as fp:
        for token in sorted(tokens):
            fp.write(f"{token}\n")
    logger.info("Vocabulaire sauvegardé dans %s (%d tokens)", output_path, len(tokens))
