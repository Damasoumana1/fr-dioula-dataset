from pathlib import Path

from src.export_csv import export_splits
from src.load_dataset import load_hf_dataset
from src.preprocess import preprocess_dataset
from src.statistics import build_vocabulary, compute_statistics, save_statistics
from src.utils import ensure_dir, logger


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "hf_fr_dioula_full"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"


def main() -> None:
    ensure_dir(RAW_DIR)
    ensure_dir(PROCESSED_DIR)
    ensure_dir(OUTPUTS_DIR)

    dataset = load_hf_dataset(raw_dir=RAW_DIR)
    dfs = preprocess_dataset(dataset, processed_dir=PROCESSED_DIR)
    export_splits(dfs, PROCESSED_DIR)

    stats = compute_statistics(dfs["cleaned"])
    save_statistics(stats, OUTPUTS_DIR / "stats_report.txt")
    build_vocabulary(dfs["cleaned"], OUTPUTS_DIR / "vocabulary.txt")

    logger.info("Pipeline terminé. Fichiers exportés dans %s", OUTPUTS_DIR)


if __name__ == "__main__":
    main()
