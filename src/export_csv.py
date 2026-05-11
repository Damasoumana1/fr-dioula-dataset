from pathlib import Path
from typing import Dict

import pandas as pd

from .utils import ensure_dir, logger


def export_splits(dfs: Dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir = ensure_dir(Path(output_dir))

    if "train" in dfs:
        dfs["train"].to_csv(output_dir / "train.csv", index=False)
        logger.info("train.csv créé : %s", output_dir / "train.csv")

    if "validation" in dfs:
        dfs["validation"].to_csv(output_dir / "validation.csv", index=False)
        logger.info("validation.csv créé : %s", output_dir / "validation.csv")

    if "test" in dfs:
        dfs["test"].to_csv(output_dir / "test.csv", index=False)
        logger.info("test.csv créé : %s", output_dir / "test.csv")

    if "cleaned" in dfs:
        dfs["cleaned"].to_csv(output_dir / "cleaned_dataset.csv", index=False)
        logger.info("cleaned_dataset.csv créé : %s", output_dir / "cleaned_dataset.csv")
