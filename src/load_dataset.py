from pathlib import Path
from typing import Optional

from datasets import DatasetDict, load_dataset

from .utils import ensure_dir, logger


def load_hf_dataset(dataset_name: str = "fvdel05/hf_fr_dioula_full", raw_dir: Optional[Path] = None) -> DatasetDict:
    if raw_dir is not None:
        raw_dir = ensure_dir(Path(raw_dir))
        logger.info("Raw dataset directory: %s", raw_dir)

    logger.info("Chargement du dataset Hugging Face '%s'...", dataset_name)
    dataset = load_dataset(dataset_name)

    if raw_dir is not None:
        logger.info("Sauvegarde du dataset brut dans %s", raw_dir)
        dataset.save_to_disk(str(raw_dir))

    logger.info("Dataset chargé avec les splits: %s", list(dataset.keys()))
    return dataset
