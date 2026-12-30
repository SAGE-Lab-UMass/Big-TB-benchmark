"""Explain the saved multi-drug MD-CNN lineage checkpoints."""

from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from parameters.locus_order import BASE_TO_COLUMN, drugs
from tb_cnn_codebase import get_one_hot, rs_encoding_to_numeric
from utils import _sample_by_drug_phenotype, select_shap_cohorts

# Share the lineage recovery metric definitions and WHO coordinate handling.
metrics_spec = spec_from_file_location(
    "sdcnn_lineage_metrics",
    HERE.parents[2] / "SD-CNN/interpretability/lineage_aware_split/map_mar.py",
)
metrics = module_from_spec(metrics_spec)
metrics_spec.loader.exec_module(metrics)


def load_config(path):
    with path.open() as handle:
        config = yaml.safe_load(handle)
    for key in ("training_config", "output_dir", "WHO_VCF_mapped_dir"):
        config[key] = (path.parent / config[key]).resolve()
    with config["training_config"].open() as handle:
        training = yaml.safe_load(handle)
    config["lineages"] = [str(lineage) for lineage in config["heldout_lineages"]]
    if not config["lineages"] or len(set(config["lineages"])) != len(config["lineages"]):
        raise ValueError("Configure at least one distinct held-out lineage")
    return config, training


def checkpoint(training, lineage):
    return Path(f'{training["saved_model_path"]}_heldout_lineage_{lineage}')


def read_split_manifests(training, lineages):
    cohort = None
    train_masks = {}
    for lineage in lineages:
        model_path = checkpoint(training, lineage)
        if not (model_path / "saved_model.pb").is_file():
            raise FileNotFoundError(f"SavedModel is missing for lineage {lineage}: {model_path}")
        path = Path(training["output_path"]) / f"heldout_lineage_{lineage}/split_manifest.csv"
        split = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("row_id")
        if split.empty or not split.index.is_unique or "" in split.index:
            raise ValueError(f"Expected a nonempty manifest with unique row IDs: {path}")
        expected = np.where(split["lineage"].eq(lineage), "test", "train")
        if not np.array_equal(split["split"], expected) or len(set(expected)) != 2:
            raise ValueError(f"Invalid lineage {lineage} train/test assignment in {path}")
        if cohort is None:
            cohort = split[["lineage"]]
        if not cohort.equals(split[["lineage"]]):
            raise ValueError(f"Lineage {lineage} manifest differs in isolate IDs, order, or labels")
        train_masks[lineage] = split["split"].eq("train").to_numpy()
    return cohort, train_masks


def input_layout(h5_path):
    # The training loader takes the first HDF5 group's key order as tensor order.
    with h5py.File(h5_path, "r") as data:
        first = data[next(iter(data))]
        return {name: first[name].shape[0] for name in first}


def encode_inputs(h5_path, layout, row_ids):
    inputs = np.zeros(
        (len(row_ids), len(BASE_TO_COLUMN), max(layout.values()), len(layout)),
        dtype=np.float32,
    )
    with h5py.File(h5_path, "r") as data:
        for index, row_id in enumerate(row_ids):
            isolate = data[row_id]
            for channel, (locus, length) in enumerate(layout.items()):
                inputs[index, :, :length, channel] = isolate[locus][:].T
    return inputs


def select_cohorts(labels, signatures, train_masks, config):
    fraction = float(config["shap_background_fraction"])
    max_background = int(config["shap_max_background"])
    seed = int(config["random_seed"])
    unique = np.flatnonzero(~pd.Series(signatures).duplicated().to_numpy())
    _, shared = select_shap_cohorts(
        labels[unique], background_fraction=fraction, max_background=max_background,
        max_explain=int(config["shap_max_explain"]), seed=seed,
    )
    explained = unique[shared]
    outside_explainer = ~np.isin(signatures, signatures[explained])
    backgrounds = {}
    for lineage, train_mask in train_masks.items():
        candidates = np.flatnonzero(train_mask & outside_explainer)
        # Choose representatives within training. A globally deduplicated
        # representative may be in the held-out lineage.
        candidates = candidates[~pd.Series(signatures[candidates]).duplicated().to_numpy()]
        if not len(candidates):
            raise ValueError(f"No unique training background remains for lineage {lineage}")
        size = min(max_background, max(1, int(fraction * len(candidates))))
        selected = _sample_by_drug_phenotype(
            labels[candidates], size, np.random.default_rng(seed)
        )
        backgrounds[lineage] = candidates[selected]
    return explained, backgrounds


def prepare_references(config, output):
    paths = sorted(config["WHO_VCF_mapped_dir"].glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No WHO mapping CSVs in {config['WHO_VCF_mapped_dir']}")
    drug_names = {drug.lower(): drug for drug in drugs}
    coordinates = {
        "gene", "rel_gapped_mutation_position_neg_strand", "rel_gapped_mutation_position_pos_strand",
    }
    references = {drug: set() for drug in drugs}
    # Read each mapped-isolate file once for all drug outputs.
    for path in paths:
        table = pd.read_csv(path, usecols=lambda col: col in coordinates or col.lower() in drug_names)
        if table.empty:
            continue
        table = metrics.create_mutations_column(table, config["has_neg_strand"])
        for column in table.columns:
            drug = drug_names.get(column.lower())
            if drug:
                resistant = table[column].astype(str).str.upper().eq("R")
                references[drug].update(table.loc[resistant, "WHO_mutation_feature"].dropna())
    rows = [(drug, feature) for drug in drugs for feature in sorted(references[drug])]
    if not rows:
        raise ValueError("The WHO mapping CSVs contain no resistant feature references")
    pd.DataFrame(rows, columns=["drug", "feature"]).to_csv(output / "relevant_features.csv", index=False)


def prepare(config, training, output, cohort, train_masks, layout):
    metadata = pd.read_parquet(training["metadata_path"], columns=[*layout, *drugs])
    metadata.index = metadata.index.astype(str)
    if not metadata.index.is_unique:
        raise ValueError("Expected unique isolate IDs in the lineage training Parquet")
    frame = metadata.loc[cohort.index]
    phenotypes, _ = rs_encoding_to_numeric(frame, drugs)
    labels = phenotypes.to_numpy(dtype=int)
    if not np.all(np.isin(labels, (-1, 0, 1))) or np.any((labels == -1).all(axis=1)):
        raise ValueError("Unexpected phenotype labels in the training split manifests")

    genotype = frame[list(layout)]
    for locus, length in layout.items():
        if not genotype[locus].str.len().eq(length).all():
            raise ValueError(f"Raw sequence lengths for {locus} differ from the model's HDF5 input")
    # The model encodes every unrecognized base as zeros.
    normalized = genotype.apply(lambda col: col.str.replace(r"[^ACTG-]", "N", regex=True))
    with h5py.File(training["h5_path"], "r") as one_hot:
        for row_id, row in normalized.iloc[[0, -1]].iterrows():
            for locus in layout:
                if not np.array_equal(get_one_hot(row[locus]), one_hot[row_id][locus][:]):
                    raise ValueError(f"Parquet sequences and one-hot inputs differ for {row_id}/{locus}")

    keys = pd.concat([normalized.reset_index(drop=True), phenotypes], axis=1)
    signatures = keys.groupby(list(keys.columns), sort=False).ngroup().to_numpy()
    explained, backgrounds = select_cohorts(labels, signatures, train_masks, config)
    sample_dir = output / "sample_manifests"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_table = cohort.join(phenotypes.set_axis(cohort.index))
    sample_table.iloc[explained].to_csv(sample_dir / "explainer_samples.csv")

    rows = []
    for lineage, background in backgrounds.items():
        sample_table.iloc[background].to_csv(sample_dir / f"background_samples_lineage_{lineage}.csv")
        print(f"Lineage {lineage}: {len(background)} background, {len(explained)} explained", flush=True)
        for column, drug in enumerate(drugs):
            rows.append({
                "drug": drug, "heldout_lineage": lineage,
                "background_count": len(background), "explainer_count": len(explained),
                "background_R": (labels[background, column] == 0).sum(),
                "background_S": (labels[background, column] == 1).sum(),
                "explainer_R": (labels[explained, column] == 0).sum(),
                "explainer_S": (labels[explained, column] == 1).sum(),
            })
    pd.DataFrame(rows).to_csv(sample_dir / "sample_selection_summary.csv", index=False)
    metrics_dir = output / "map_mar"
    metrics_dir.mkdir(exist_ok=True)
    prepare_references(config, metrics_dir)


def max_shap(explainer, inputs, batch_size):
    if batch_size < 1 or not len(inputs):
        raise ValueError("SHAP needs a positive batch size and a nonempty explainer cohort")
    maximum = np.zeros((*inputs.shape[2:], len(drugs)), dtype=np.float64)
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        values = explainer.shap_values(batch)
        if isinstance(values, (list, tuple)):
            values = np.stack(values, axis=-1)
        if values.shape != (*batch.shape, len(drugs)):
            raise ValueError(f"Unexpected model SHAP dimensions: {values.shape}")
        collapsed = np.abs(values).sum(axis=1).max(axis=0)
        np.maximum(maximum, collapsed, out=maximum)
        print(f"Explained {start + len(batch)}/{len(inputs)} isolates", flush=True)
    return maximum


def run_lineage(config, training, output, lineage, layout):
    import matplotlib.pyplot as plt
    import shap
    from tensorflow.keras import backend as K, models

    sample_dir = output / "sample_manifests"
    background = pd.read_csv(
        sample_dir / f"background_samples_lineage_{lineage}.csv",
        dtype={"row_id": str}, keep_default_na=False,
    )
    explained = pd.read_csv(
        sample_dir / "explainer_samples.csv", dtype={"row_id": str}, keep_default_na=False,
    )
    cohort, train_masks = read_split_manifests(training, [lineage])
    training_ids = set(cohort.index[train_masks[lineage]])
    if not set(background["row_id"]).issubset(training_ids):
        raise ValueError(f"Background contains isolates outside lineage {lineage}'s training set")
    if set(background["row_id"]) & set(explained["row_id"]):
        raise ValueError(f"Background and explainer share isolate IDs in lineage {lineage}")
    model = models.load_model(checkpoint(training, lineage), compile=False, custom_objects={"K": K})
    input_shape = (len(BASE_TO_COLUMN), max(layout.values()), len(layout))
    if tuple(model.input_shape[1:]) != input_shape or model.output_shape[-1] != len(drugs):
        raise ValueError(f"Unexpected input or output shape for checkpoint {model.name}")
    x_background = encode_inputs(training["h5_path"], layout, background["row_id"])
    x_explained = encode_inputs(training["h5_path"], layout, explained["row_id"])
    maximum = max_shap(shap.DeepExplainer(model, x_background), x_explained, int(config["shap_batch_size"]))

    metrics_dir = output / "map_mar"
    references = pd.read_csv(metrics_dir / "relevant_features.csv").groupby("drug")["feature"].agg(set)
    rows = []
    for column, drug in enumerate(drugs):
        ranked = pd.concat(
            [
                pd.DataFrame({
                    "gene": locus.removesuffix(".fasta"), "position": np.arange(length),
                    "max_abs_shap": maximum[:length, channel, column],
                })
                for channel, (locus, length) in enumerate(layout.items())
            ],
            ignore_index=True,
        ).sort_values("max_abs_shap", ascending=False, kind="stable")
        drug_dir = output / "shap_values" / drug / f"heldout_lineage_{lineage}"
        drug_dir.mkdir(parents=True, exist_ok=True)
        ranked.to_csv(drug_dir / "ranked_shap.csv", index=False)
        top = ranked.head(int(config["top_n_positions"]))
        features = top["gene"] + "_" + top["position"].astype(str)
        features.to_frame("feature").to_csv(drug_dir / "selected_features.csv", index=False)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(features.iloc[:10][::-1], top["max_abs_shap"].iloc[:10][::-1])
        ax.set_xlabel("Maximum absolute SHAP")
        ax.set_title(f"{drug} · lineage {lineage} held out")
        fig.savefig(drug_dir / "shap_summary.png", bbox_inches="tight")
        plt.close(fig)
        relevant = references.get(drug)
        if relevant:
            for row in metrics.compute_map_mar_rows(features.tolist(), relevant, config["k_values"]):
                rows.append({"drug": drug, "heldout_lineage": lineage, **row})
        else:
            print(f"MAP/MAR skipped for {drug} because it has no mapped resistant references")
    pd.DataFrame(rows).to_csv(metrics_dir / f"map_mar_heldout_lineage_{lineage}.csv", index=False)


def combine(output, lineages):
    folder = output / "map_mar"
    rows = pd.concat(
        [pd.read_csv(folder / f"map_mar_heldout_lineage_{lineage}.csv") for lineage in lineages],
        ignore_index=True,
    )
    for drug, drug_rows in rows.groupby("drug"):
        drug_rows.to_csv(folder / f"map_mar_{drug}_by_lineage.csv", index=False)
        mean = metrics.mean_map_mar_rows(drug_rows)
        mean.insert(0, "drug", drug)
        mean.to_csv(folder / f"map_mar_{drug}_mean.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--check-inputs", action="store_true")
    stage.add_argument("--prepare", action="store_true")
    stage.add_argument("--heldout-lineage")
    stage.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    config, training = load_config(args.config.resolve())
    output = args.output_dir or config["output_dir"]
    lineages = config["lineages"]
    if args.combine:
        combine(output, lineages)
        return
    if args.heldout_lineage and args.heldout_lineage not in lineages:
        parser.error(f"Configured holdouts are {', '.join(lineages)}")

    layout = input_layout(training["h5_path"])
    if args.heldout_lineage:
        run_lineage(config, training, output, args.heldout_lineage, layout)
        return
    cohort, train_masks = read_split_manifests(training, lineages)
    columns = set(pq.ParquetFile(training["metadata_path"]).schema_arrow.names)
    if missing := set(layout).union(drugs) - columns:
        raise ValueError(f"Training Parquet columns missing: {sorted(missing)}")
    print(f"Checked lineages {', '.join(lineages)}, {len(cohort)} isolates and {len(layout)} loci")
    if args.prepare:
        prepare(config, training, output, cohort, train_masks, layout)


if __name__ == "__main__":
    main()
