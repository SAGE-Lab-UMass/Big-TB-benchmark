import json
import os
import sys
import yaml
import joblib
import shap
import sparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from datetime import datetime
from sklearn.model_selection import train_test_split, KFold
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

from tb_cnn_codebase import *
from parameters.locus_order import locus_order, drugs, BASE_TO_COLUMN
from map_mar import get_confident_mutation_hits
from utils import *

def load_geno_pheno_dataset(config):
    parquet_file = config["metadata_path"]
    h5_file = config["h5_path"]
    if os.path.isfile(parquet_file) and os.path.isfile(h5_file):
        print("Found existing parquet/HDF5 files.")
    else:
        print("creating genotype-phenotype df dataset")
        make_geno_pheno_dataset(**config)
        print("done!\n")

    print("loading combined genotype-phenotype data")
    df_geno_pheno = load_combined_geno_pheno(**config)
    print(f"Loaded {len(df_geno_pheno)} isolates.\n")

    return df_geno_pheno


def parse_arguments():
    if len(sys.argv) < 2:
        raise ValueError("Usage: python script.py <parameter_file.yaml>")
    return sys.argv[1]

def load_config(input_file):
    with open(input_file, "r") as f:
        config = yaml.safe_load(f)
    config_dir = os.path.dirname(os.path.abspath(input_file))
    for key in ("output_path", "deduplicated_data_output_path", "dedup_seed_path"):
        if config.get(key) is not None:
            config[key] = os.path.normpath(os.path.join(config_dir, config[key]))
    return config

def load_and_filter_data(config):
    print("\nloading and filtering data...")
    print("loading pkl geno-pheno file")
    # df_geno_pheno = pd.read_pickle(config["pkl_file"]).reset_index(drop=True)

    df_geno_pheno = load_geno_pheno_dataset(config)
    print("Columns in df_geno_pheno: ", df_geno_pheno.columns)

    # Assuming df_geno_pheno is your DataFrame
    # example_array = df_geno_pheno.loc[df_geno_pheno.first_valid_index(), "gid.fasta_one_hot"]

    print("\nloading sparse X matrix")
    # X_sparse = sparse.load_npz(config["pkl_file_sparse_train"])
    # X_sparse = joblib.load("X_sparse.joblib")
    X_sparse_path = config["X_sparse_path"]
    # ---------------------------------------------------
    # Check if file exists
    # ---------------------------------------------------
    if os.path.exists(X_sparse_path):
        print(f"Loading existing X_sparse from: {X_sparse_path}")
        X_sparse = sparse.load_npz(X_sparse_path)
        print(f"Loaded X_sparse with shape {X_sparse.shape} and {X_sparse.nnz} non-zero entries")

    # ---------------------------------------------------
    # Else create and save it
    # ---------------------------------------------------
    else:
        print("Creating X_sparse ...")
        X_all = create_X(df_geno_pheno, config["drug"])
        X_sparse = sparse.COO(X_all)
        del X_all  # free memory

        os.makedirs(os.path.dirname(X_sparse_path), exist_ok=True)
        sparse.save_npz(X_sparse_path, X_sparse)
        print(f"Saved new X_sparse at: {X_sparse_path}")

    print("\nencoding data")
    y_df, y_array = rs_encoding_to_numeric(df_geno_pheno, config["drug"])
    y_matrix = y_df.values.astype(int)
    y_matrix = y_matrix.reshape(-1, 1)
    print("Done encoding data")

    # Filter only the isolates with any resistance annotation
    mask_valid = (y_matrix != -1).ravel()
    # y_matrix = y_matrix[mask_valid]
    # idx = np.where(y_matrix.sum(axis=1) != -len(drugs))

    # index of the required drug from drugs list
    # drug_index = drugs.index(config["drug"])

    # select that column from y_matrix
    # y_matrix = y_matrix[:, drug_index]

    # Deduplicate data if path provided
    X_valid = X_sparse[mask_valid].todense()
    y_valid = y_matrix[mask_valid]
    df_geno_pheno_valid = df_geno_pheno[mask_valid].reset_index(drop=True)
    print(f"After filtering for valid labels, X shape: {X_valid.shape}, y shape: {y_valid.shape}")

    full_indices = dedup_and_save_indices(
        X_valid, y_valid, out_dir=config["deduplicated_data_output_path"],
        seed_path=config.get("dedup_seed_path"),
    )
    X_dedup = X_valid[full_indices]
    y_dedup = y_valid[full_indices]
    df_geno_pheno_dedup = df_geno_pheno_valid.iloc[full_indices].reset_index(drop=True)

    # return X_sparse[mask_valid].todense(), y_matrix[mask_valid], df_geno_pheno
    return X_dedup, y_dedup, df_geno_pheno_dedup

def get_cnn_model(input_shape, filter_size):
    model = models.Sequential()
    model.add(layers.Conv2D(
        64, (5, filter_size),
        activation='relu',
        data_format='channels_last',
        input_shape=input_shape.shape[1:]
    ))
    model.add(layers.Conv2D(64, (1, 12), activation='relu'))
    model.add(layers.MaxPooling2D((1, 3)))
    model.add(layers.Conv2D(32, (1, 3), activation='relu'))
    model.add(layers.Conv2D(32, (1, 3), activation='relu'))
    model.add(layers.MaxPooling2D((1, 3)))
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dense(1, activation='sigmoid'))

    opt = Adam(learning_rate=np.exp(-9.0))
    model.compile(optimizer=opt,
                    loss=masked_multi_weighted_bce,
                    metrics=[masked_weighted_accuracy])
    return model

def build_feature_names(frame, drug):
    """Build names in tensor order and record the unpadded locus lengths."""
    available = [column for column in frame.columns if column.endswith("_one_hot")]
    columns = [
        column for locus in DRUG_TO_LOCI[drug] for column in available
        if locus.lower() in column.lower()
    ]
    locus_lengths = {
        column.removesuffix("_one_hot").removesuffix(".fasta"): frame.iloc[0][column].shape[0]
        for column in columns
    }
    longest = max(locus_lengths.values())
    feature_names = [f"{gene}_{position}" for gene in locus_lengths for position in range(longest)]
    return feature_names, locus_lengths


def run_cnn_with_shap(config):
    drug = config["drug"]
    background_fraction = float(config.get("shap_background_fraction", 0.1))
    top_n_positions = int(config.get("top_n_positions", 100))
    if not 0 < background_fraction < 1 or top_n_positions < 1:
        raise ValueError("Use a background fraction between zero and one and a positive top_n_positions")

    X, y, df_geno_pheno = load_and_filter_data(config)
    print(f"Data loaded. X shape: {X.shape}, y shape: {y.shape}")
    feature_names, locus_lengths = build_feature_names(df_geno_pheno, drug)
    shap_output_dir = os.path.join(config["output_path"], "shap_values")
    os.makedirs(shap_output_dir, exist_ok=True)
    shap_values_path = os.path.join(shap_output_dir, f"shap_values_{drug}.npy")
    metadata_path = os.path.join(shap_output_dir, "cache_metadata.json")
    model_path = config["saved_model_path"]
    signature = {
        "background_fraction": background_fraction,
        "model_path": os.path.abspath(model_path),
        "model_mtime_ns": os.stat(model_path).st_mtime_ns,
        "input_files": {
            os.path.abspath(config[key]): os.stat(config[key]).st_mtime_ns
            for key in ("metadata_path", "X_sparse_path")
        },
        "input_shape": list(X.shape),
        "locus_lengths": locus_lengths,
    }
    cached_signature = None
    if os.path.isfile(metadata_path):
        with open(metadata_path, encoding="utf-8") as handle:
            cached_signature = json.load(handle)
    if cached_signature == signature and os.path.isfile(shap_values_path):
        shap_values = np.load(shap_values_path)
    else:
        model = models.load_model(
            model_path, custom_objects={
                "masked_weighted_accuracy": masked_weighted_accuracy,
                "masked_multi_weighted_bce": masked_multi_weighted_bce,
            }, compile=False,
        )
        shap_values = compute_shap_for_drug(
            model, X, feature_names, shap_output_dir,
            is_deep_model=True, y=y, background_frac=background_fraction,
        )
        np.save(shap_values_path, shap_values)
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(signature, handle, indent=2)

    ranked = rank_features_by_max_shap(shap_values, feature_names, locus_lengths)
    ranked[["gene", "position", "max_abs_shap"]].to_csv(
        os.path.join(shap_output_dir, "ranked_shap.csv"), index=False
    )
    ranked[["feature"]].head(top_n_positions).to_csv(
        os.path.join(shap_output_dir, "selected_features.csv"), index=False
    )
    plot_shap_summary(ranked, config["output_path"], drug)
    return ranked["feature"].tolist()


def main():
    config = load_config(parse_arguments())
    drug = config["drug"]
    ranked_features = run_cnn_with_shap(config)
    get_confident_mutation_hits(
        config["WHO_VCF_mapped_dir"],
        ranked_features,
        [],
        drug,
        model_type=config["model_type"],
        has_neg_strand=bool(config["has_neg_strand"]),
        output_csv=os.path.join(config["output_path"], "map_mar", f"map_mar_{drug}.csv"),
    )


if __name__ == "__main__":
    main()
