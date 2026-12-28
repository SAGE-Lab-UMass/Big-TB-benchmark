"""Run regression interpretability for every eligible held-out lineage of a drug.

Load the finalized model for each holdout and rank its features by maximum
absolute SHAP across explained isolates.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
import yaml


THIS_DIR = Path(__file__).resolve().parent
INTERPRETABILITY_DIR = THIS_DIR.parent

# Import the lineage-aware metric module before adding the parent directory to
# sys.path (the parent also contains the random-split module named map_mar).
from map_mar import (  # noqa: E402
    K_VALUES,
    compute_map_mar_rows,
    load_relevant_features,
    mean_map_mar_rows,
)

if str(INTERPRETABILITY_DIR) not in sys.path:
    sys.path.insert(0, str(INTERPRETABILITY_DIR))

from parameters.locus_order import DRUG_TO_LOCI  # noqa: E402


DEFAULT_MODEL_FILENAME = "LogisticRegressionCV.model"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameter_file", help="YAML configuration file")
    parser.add_argument(
        "--drug",
        help="Override the drug in the YAML file (useful for the all-drug runner)",
    )
    parser.add_argument("--list-drugs", action="store_true", help="List drugs with saved holdout models and predictions")
    return parser.parse_args()


def load_config(parameter_file: str | Path, drug_override: str | None = None) -> dict[str, Any]:
    config_path = Path(parameter_file).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {parameter_file}")
    for key in ("model_dir", "genotype_sites_file", "input_data_file", "WHO_VCF_mapped_dir", "output_dir"):
        config[key] = config_path.parent / config[key]
    if drug_override:
        config["drug"] = drug_override
    config["drug"] = str(config["drug"]).upper()
    return config


def discover_eligible_lineages(
    model_dir: str | Path,
    drug: str,
    model_filename: str = DEFAULT_MODEL_FILENAME,
) -> list[tuple[str, Path, Path]]:
    """Return held-out lineages that have the model used for test evaluation."""
    drug_dir = Path(model_dir) / drug
    if not drug_dir.is_dir():
        raise FileNotFoundError(f"Training output for {drug} not found: {drug_dir}")

    eligible: list[tuple[str, Path, Path]] = []
    for lineage_dir in drug_dir.glob("heldout_lineage_*"):
        if not lineage_dir.is_dir():
            continue
        lineage = lineage_dir.name.removeprefix("heldout_lineage_")
        model_path = lineage_dir / "saved_models" / model_filename
        test_predictions = lineage_dir / "test_predictions.csv"
        split_manifest = lineage_dir / "split_manifest.csv"
        if model_path.is_file() and test_predictions.is_file():
            if not split_manifest.is_file():
                raise FileNotFoundError(
                    f"Training split manifest for {drug} lineage {lineage} is missing: "
                    f"{split_manifest}"
                )
            eligible.append((lineage, model_path, split_manifest))
        elif model_path.is_file():
            print(
                f"[warn] Ignoring lineage {lineage}: model exists but test_predictions.csv is missing"
            )

    def lineage_sort_key(item: tuple[str, Path, Path]) -> tuple[int, int | str]:
        lineage = item[0]
        return (0, int(lineage)) if lineage.isdigit() else (1, lineage)

    eligible.sort(key=lineage_sort_key)
    if not eligible:
        raise ValueError(
            f"No eligible held-out lineages for {drug}; expected both {model_filename} "
            f"and test_predictions.csv below {drug_dir}/heldout_lineage_*"
        )
    return eligible


def read_genotype_columns(genotype_sites_file: str | Path, drug: str) -> list[str]:
    if drug not in DRUG_TO_LOCI:
        raise ValueError(f"No locus definition is available for drug {drug}")
    genotypes_df = pd.read_csv(genotype_sites_file, index_col=0)
    selected_loci = {f"/{gene}" for gene in DRUG_TO_LOCI[drug]}
    drug_genotypes = genotypes_df[genotypes_df["locus"].isin(selected_loci)]
    columns = [
        f"{locus}_{site}"
        for locus, site in zip(drug_genotypes["locus"], drug_genotypes["sites"])
    ]
    if not columns:
        raise ValueError(f"No genotype columns were selected for {drug}")
    return columns


def deduplicate_indices(
    X: pd.DataFrame,
    y: pd.Series,
    cache_path: str | Path,
) -> np.ndarray:
    """Deduplicate (genotype, phenotype) pairs as in the random-split workflow."""
    cache_path = Path(cache_path)
    if cache_path.is_file():
        indices = np.load(cache_path)
        if len(indices) > 0 and int(indices.max()) < len(X):
            print(f"Loaded {len(indices)} cached deduplicated rows from {cache_path}")
            return indices
        print(f"[warn] Rebuilding stale deduplication cache {cache_path}")

    X_values = X.to_numpy()
    y_values = y.to_numpy()
    seen: set[tuple[bytes, object]] = set()
    unique_indices: list[int] = []
    for index in range(len(X_values)):
        y_value = y_values[index]
        if pd.isna(y_value):
            normalized_y: object = "NaN"
        else:
            normalized_y = y_value.item() if hasattr(y_value, "item") else y_value
        key = (X_values[index].tobytes(), normalized_y)
        if key not in seen:
            seen.add(key)
            unique_indices.append(index)

    indices = np.asarray(unique_indices, dtype=np.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, indices)
    print(f"Deduplicated {len(X)} -> {len(indices)} rows and saved {cache_path}")
    return indices


def prepare_interpretability_data(
    input_data_file: str | Path,
    genotype_columns: list[str],
    drug: str,
    dedup_cache: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    input_df = pd.read_csv(input_data_file, index_col=0, low_memory=False)
    missing = sorted(set(genotype_columns + [drug]) - set(input_df.columns))
    if missing:
        raise ValueError(f"Input data is missing columns: {missing[:10]}")

    input_df.index = input_df.index.map(str)
    if input_df.index.has_duplicates:
        raise ValueError("Input data row IDs must be unique")

    indices = deduplicate_indices(input_df[genotype_columns], input_df[drug], dedup_cache)
    deduplicated = input_df.iloc[indices]
    valid = deduplicated.dropna(subset=[drug])
    X = valid[genotype_columns]
    y = pd.to_numeric(valid[drug], errors="raise").astype(int)
    if len(X) < 2:
        raise ValueError(f"Not enough non-missing samples for {drug}")
    return input_df[genotype_columns], X, y


def select_background_indices(
    y: pd.Series,
    background_fraction: float,
    max_background: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Match the stratified background/explanation split used for random split."""
    if not 0 < background_fraction < 1:
        raise ValueError("shap_background_fraction must be between 0 and 1")
    if max_background < 1:
        raise ValueError("shap_max_background must be positive")

    labels = y.to_numpy(dtype=int)
    indices = np.arange(len(labels))
    class_counts = pd.Series(labels).value_counts()
    can_stratify = len(class_counts) > 1 and int(class_counts.min()) >= 2

    if can_stratify:
        background, explanation = train_test_split(
            indices,
            train_size=background_fraction,
            stratify=labels,
            random_state=seed,
        )
    else:
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(indices)
        background_size = min(len(indices) - 1, max(1, round(background_fraction * len(indices))))
        background, explanation = shuffled[:background_size], shuffled[background_size:]

    if len(background) > max_background:
        background_labels = labels[background]
        background_counts = pd.Series(background_labels).value_counts()
        if len(background_counts) > 1 and int(background_counts.min()) >= 2:
            background, _ = train_test_split(
                background,
                train_size=max_background,
                stratify=background_labels,
                random_state=seed,
            )
        else:
            background = np.random.default_rng(seed).choice(
                background, size=max_background, replace=False
            )
        mask = np.ones(len(indices), dtype=bool)
        mask[background] = False
        explanation = indices[mask]

    return np.asarray(background), np.asarray(explanation)


def _normalize_shap_values(values: Any) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError(f"Expected one SHAP output for binary regression; got {len(values)}")
        values = values[0]
    values = np.asarray(values)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D SHAP matrix; got shape {values.shape}")
    return values


def load_training_labels(split_manifest: str | Path) -> pd.Series:
    """Load the exact rows and labels used to train one held-out-lineage model."""
    manifest = pd.read_csv(split_manifest, dtype={"row_id": str})
    required = {"row_id", "label", "split"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Split manifest {split_manifest} is missing columns: {missing}")

    manifest["row_id"] = manifest["row_id"].astype(str)
    training = manifest.loc[
        manifest["split"].astype(str).str.strip().str.lower().eq("train"),
        ["row_id", "label"],
    ].copy()
    if training.empty:
        raise ValueError(f"Split manifest has no training rows: {split_manifest}")
    if training["row_id"].duplicated().any():
        raise ValueError(f"Split manifest has duplicate training row IDs: {split_manifest}")

    training["label"] = pd.to_numeric(training["label"], errors="raise").astype(int)
    invalid_labels = sorted(set(training["label"]) - {0, 1})
    if invalid_labels:
        raise ValueError(
            f"Split manifest {split_manifest} has labels outside 0/1: {invalid_labels}"
        )
    return training.set_index("row_id")["label"]


def _row_signatures(X: pd.DataFrame, y: pd.Series) -> list[tuple[bytes, int]]:
    """Return exact (genotype, phenotype) signatures in dataframe row order."""
    values = X.to_numpy()
    labels = y.to_numpy(dtype=int)
    return [(values[index].tobytes(), int(labels[index])) for index in range(len(X))]


def select_lineage_background(
    X_full: pd.DataFrame,
    training_labels: pd.Series,
    X_explanation: pd.DataFrame,
    y_explanation: pd.Series,
    *,
    max_background: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Select a unique training-only background disjoint from the fixed explainer."""
    if max_background < 1:
        raise ValueError("shap_max_background must be positive")

    missing_training_rows = training_labels.index.difference(X_full.index)
    if len(missing_training_rows):
        raise ValueError(
            f"{len(missing_training_rows)} training row IDs are absent from the input data; "
            f"first missing IDs: {missing_training_rows[:10].tolist()}"
        )

    explanation_ids = set(X_explanation.index.astype(str))
    candidate_ids = training_labels.index[~training_labels.index.isin(explanation_ids)]
    X_candidates = X_full.loc[candidate_ids]
    y_candidates = training_labels.loc[candidate_ids]

    # The random-split workflow deduplicates before separating background and
    # explainer data.  Excluding explainer signatures here gives the lineage
    # workflow the same pattern-level disjointness, not merely row-ID disjointness.
    explanation_signatures = set(_row_signatures(X_explanation, y_explanation))
    seen: set[tuple[bytes, int]] = set()
    unique_positions: list[int] = []
    for position, signature in enumerate(_row_signatures(X_candidates, y_candidates)):
        if signature in explanation_signatures or signature in seen:
            continue
        seen.add(signature)
        unique_positions.append(position)

    if not unique_positions:
        raise ValueError(
            "No unique training background samples remain after excluding the fixed explainer"
        )

    X_unique = X_candidates.iloc[unique_positions]
    y_unique = y_candidates.iloc[unique_positions]
    candidate_count = len(X_unique)

    if candidate_count > max_background:
        positions = np.arange(candidate_count)
        labels = y_unique.to_numpy(dtype=int)
        class_counts = pd.Series(labels).value_counts()
        can_stratify = len(class_counts) > 1 and int(class_counts.min()) >= 2
        if can_stratify:
            try:
                selected_positions, _ = train_test_split(
                    positions,
                    train_size=max_background,
                    stratify=labels,
                    random_state=seed,
                )
            except ValueError:
                selected_positions = np.random.default_rng(seed).choice(
                    positions, size=max_background, replace=False
                )
        else:
            selected_positions = np.random.default_rng(seed).choice(
                positions, size=max_background, replace=False
            )
        X_background = X_unique.iloc[selected_positions]
        y_background = y_unique.iloc[selected_positions]
    else:
        X_background = X_unique
        y_background = y_unique

    background_signatures = _row_signatures(X_background, y_background)
    if len(background_signatures) != len(set(background_signatures)):
        raise AssertionError("Background contains duplicate genotype/phenotype signatures")
    if set(background_signatures) & explanation_signatures:
        raise AssertionError("Background and explainer genotype/phenotype signatures overlap")
    if not set(X_background.index).issubset(set(training_labels.index)):
        raise AssertionError("Background contains rows outside the model training set")
    if not set(X_background.index).isdisjoint(explanation_ids):
        raise AssertionError("Background and explainer row IDs overlap")
    if len(X_background) > max_background:
        raise AssertionError("Background exceeds shap_max_background")

    return X_background, y_background, candidate_count


def save_sample_manifest(path: str | Path, X: pd.DataFrame, y: pd.Series) -> None:
    """Save row IDs and labels for an auditable SHAP sample set."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "row_id": X.index.astype(str),
            "label": y.to_numpy(dtype=int),
        }
    ).to_csv(output_path, index=False)


def compute_max_abs_shap(
    model: Any,
    X_background: pd.DataFrame,
    X_explanation: pd.DataFrame,
    y_explanation: pd.Series,
    output_dir: str | Path,
    *,
    batch_size: int,
    save_shap_values: bool,
) -> pd.Series:
    """Compute maximum absolute linear SHAP scores in bounded-memory batches."""
    if batch_size < 1:
        raise ValueError("shap_batch_size must be positive")
    if model.coef_.shape[1] != X_explanation.shape[1]:
        raise ValueError(
            f"Model expects {model.coef_.shape[1]} features but "
            f"{X_explanation.shape[1]} were selected"
        )
    if X_background.shape[1] != X_explanation.shape[1]:
        raise ValueError("Background and explainer feature counts differ")
    if len(X_explanation) != len(y_explanation):
        raise ValueError("Explainer samples and labels have different lengths")

    background_values = X_background.to_numpy()
    explanation_values = X_explanation.to_numpy()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    explainer = shap.LinearExplainer(model, background_values)
    shap_file = output_path / "shap_values.npy"
    shap_memmap = None
    if save_shap_values:
        shap_memmap = np.lib.format.open_memmap(
            shap_file,
            mode="w+",
            dtype=np.float64,
            shape=(len(X_explanation), X_explanation.shape[1]),
        )

    absolute_max = np.zeros(X_explanation.shape[1], dtype=np.float64)
    for start in range(0, len(X_explanation), batch_size):
        stop = min(start + batch_size, len(X_explanation))
        values = _normalize_shap_values(explainer.shap_values(explanation_values[start:stop]))
        np.maximum(absolute_max, np.abs(values).max(axis=0), out=absolute_max)
        if shap_memmap is not None:
            shap_memmap[start:stop] = values

    if shap_memmap is not None:
        shap_memmap.flush()
        del shap_memmap
    elif shap_file.exists():
        # Avoid leaving a stale full matrix after a later run disables saving.
        shap_file.unlink()

    np.save(output_path / "explained_labels.npy", y_explanation.to_numpy(dtype=int))
    return pd.Series(absolute_max, index=X_explanation.columns, name="max_abs_shap")


def run(config: dict[str, Any]) -> tuple[Path, Path]:
    drug = config["drug"]
    model_filename = config.get("model_filename", DEFAULT_MODEL_FILENAME)
    eligible = discover_eligible_lineages(config["model_dir"], drug, model_filename)
    print(f"{drug}: eligible held-out lineages = {[lineage for lineage, _, _ in eligible]}")

    genotype_columns = read_genotype_columns(config["genotype_sites_file"], drug)
    output_dir = Path(config["output_dir"])
    map_mar_dir = output_dir / "map_mar"
    dedup_cache = output_dir / "dedup_geno_data" / f"{drug}_full_dedup_indices.npy"
    X_full, X, y = prepare_interpretability_data(
        config["input_data_file"], genotype_columns, drug, dedup_cache
    )
    print(f"{drug}: interpreting {len(X)} deduplicated non-missing samples, {X.shape[1]} features")

    background_fraction = float(config.get("shap_background_fraction", 0.1))
    max_background = int(config.get("shap_max_background", 160))
    seed = int(config.get("random_seed", 42))
    _, explanation_indices = select_background_indices(
        y, background_fraction, max_background, seed
    )
    X_explanation = X.iloc[explanation_indices]
    y_explanation = y.iloc[explanation_indices]
    drug_shap_dir = output_dir / "shap_values" / drug
    save_sample_manifest(
        drug_shap_dir / "explainer_samples.csv", X_explanation, y_explanation
    )
    print(f"{drug}: fixed explainer samples = {len(X_explanation)}")

    relevant = load_relevant_features(
        config["WHO_VCF_mapped_dir"],
        drug,
        bool(config.get("has_neg_strand", False)),
        map_mar_dir / f"relevant_features_{drug}.csv",
    )
    print(f"{drug}: found {len(relevant)} resistant WHO features")

    k_values: Iterable[int] = config.get("k_values", K_VALUES)
    top_n_positions = int(config.get("top_n_positions", 100))
    if top_n_positions < 1:
        raise ValueError("top_n_positions must be positive")
    lineage_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    for lineage, model_path, split_manifest in eligible:
        print(f"{drug} lineage {lineage}: loading {model_path}")
        model = joblib.load(model_path)
        lineage_shap_dir = drug_shap_dir / f"heldout_lineage_{lineage}"
        training_labels = load_training_labels(split_manifest)
        X_background, y_background, candidate_count = select_lineage_background(
            X_full,
            training_labels,
            X_explanation,
            y_explanation,
            max_background=max_background,
            seed=seed,
        )
        save_sample_manifest(
            lineage_shap_dir / "background_samples.csv", X_background, y_background
        )
        selection_rows.append(
            {
                "drug": drug,
                "heldout_lineage": lineage,
                "explainer_count": len(X_explanation),
                "unique_background_candidates": candidate_count,
                "background_count": len(X_background),
                "background_label_0": int((y_background == 0).sum()),
                "background_label_1": int((y_background == 1).sum()),
            }
        )
        print(
            f"{drug} lineage {lineage}: unique training background candidates = "
            f"{candidate_count}, selected = {len(X_background)}"
        )
        max_abs = compute_max_abs_shap(
            model,
            X_background,
            X_explanation,
            y_explanation,
            lineage_shap_dir,
            batch_size=int(config.get("shap_batch_size", 512)),
            save_shap_values=bool(config.get("save_shap_values", False)),
        )
        ranked = (
            max_abs.sort_values(ascending=False, kind="stable")
            .rename_axis("feature")
            .reset_index()
        )
        ranked["feature"] = ranked["feature"].str.strip("/")
        ranked[["gene", "position"]] = ranked["feature"].str.rsplit("_", n=1, expand=True)
        ranked["position"] = ranked["position"].astype(int)
        ranked[["gene", "position", "max_abs_shap"]].to_csv(
            lineage_shap_dir / "ranked_shap.csv", index=False
        )
        ranked[["feature"]].head(top_n_positions).to_csv(
            lineage_shap_dir / "selected_features.csv", index=False
        )

        top = ranked.head(10).iloc[::-1]
        figure, axes = plt.subplots()
        axes.barh(top["feature"], top["max_abs_shap"])
        axes.set_xlabel("Maximum absolute SHAP score")
        figure.savefig(lineage_shap_dir / "shap_summary.png", bbox_inches="tight")
        plt.close(figure)

        for metric_row in compute_map_mar_rows(ranked["feature"].tolist(), relevant, k_values):
            lineage_rows.append(
                {
                    "drug": drug,
                    "heldout_lineage": lineage,
                    **metric_row,
                }
            )

    by_lineage = pd.DataFrame(lineage_rows).sort_values(["heldout_lineage", "k"])
    mean_rows = mean_map_mar_rows(by_lineage)
    mean_rows.insert(0, "drug", drug)

    pd.DataFrame(selection_rows).to_csv(
        drug_shap_dir / "sample_selection_summary.csv", index=False
    )

    map_mar_dir.mkdir(parents=True, exist_ok=True)
    by_lineage_path = map_mar_dir / f"map_mar_{drug}_by_lineage.csv"
    mean_path = map_mar_dir / f"map_mar_{drug}_mean.csv"
    by_lineage.to_csv(by_lineage_path, index=False)
    mean_rows.to_csv(mean_path, index=False)
    print(f"Saved lineage-level metrics to {by_lineage_path}")
    print(f"Saved mean metrics to {mean_path}")
    return by_lineage_path, mean_path


def main() -> None:
    args = parse_arguments()
    config = load_config(args.parameter_file, args.drug)
    if args.list_drugs:
        model_filename = config.get("model_filename", DEFAULT_MODEL_FILENAME)
        drugs = {
            model.parents[2].name
            for model in config["model_dir"].glob(f"*/heldout_lineage_*/saved_models/{model_filename}")
            if model.is_file() and (model.parents[1] / "test_predictions.csv").is_file()
        }
        if not drugs:
            raise FileNotFoundError(f"No eligible lineage models found under {config['model_dir']}")
        print(*sorted(drugs), sep="\n")
        return
    run(config)


if __name__ == "__main__":
    main()
