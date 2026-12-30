import os
import sys
import yaml
import numpy as np
import shap
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

from tb_cnn_codebase import (
    create_X,
    get_one_hot,
    masked_multi_weighted_bce,
    masked_weighted_accuracy,
    rs_encoding_to_numeric,
)
from parameters.locus_order import locus_order, drugs, BASE_TO_COLUMN
from map_mar import get_confident_mutation_hits
from utils import compute_shap_values, get_imp_features_by_summary, plot_shap_summary

shap.initjs()


def parse_arguments():
    if len(sys.argv) < 2:
        raise ValueError("Usage: python script.py <parameter_file.yaml>")
    return sys.argv[1]

def load_config(input_file):
    with open(input_file, "r") as f:
        return yaml.safe_load(f)

def load_and_filter_data(config):
    """Build the shared SHAP pool from all isolates with a drug label."""
    locus_columns = [f"{locus}.fasta" for locus in locus_order]
    frame = pd.read_parquet(
        config["metadata_path"], columns=locus_columns + drugs
    ).reset_index(drop=True)
    phenotypes, _ = rs_encoding_to_numeric(frame, drugs)
    phenotypes = phenotypes.astype(int)

    labeled = phenotypes.ne(-1).any(axis=1)
    genotypes = frame.loc[labeled, locus_columns]
    phenotypes = phenotypes.loc[labeled]
    if genotypes.empty:
        raise ValueError("The MD-CNN SHAP dataset contains no labeled isolates")
    if genotypes.isna().any().any():
        raise ValueError("The MD-CNN SHAP dataset is missing sequences for labeled isolates")

    # The model encodes all unrecognized bases as zeros. Treat them as equal
    # when comparing genotypes, and preserve differences in any drug label.
    genotypes = genotypes.apply(
        lambda column: column.str.replace(r"[^ACTG-]", "N", regex=True)
    )
    unique = ~pd.concat([genotypes, phenotypes], axis=1).duplicated()
    print(f"MD-CNN SHAP pool: {int(unique.sum())} unique rows from {len(genotypes)} labeled isolates")
    return genotypes.loc[unique].reset_index(drop=True), phenotypes.loc[unique].to_numpy()

def get_cnn_model(input_shape, filter_size):
    kernel_size = len(BASE_TO_COLUMN)
    model = models.Sequential([
        layers.Conv2D(64, (kernel_size, filter_size), activation='relu', input_shape=input_shape),
        layers.Lambda(lambda x: tf.squeeze(x, 1)),
        layers.Conv1D(64, 12, activation='relu'),
        layers.MaxPooling1D(3),
        layers.Conv1D(32, 3, activation='relu'),
        layers.Conv1D(32, 3, activation='relu'),
        layers.MaxPooling1D(3),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dense(256, activation='relu'),
        layers.Dense(len(drugs), activation='sigmoid')
    ])
    model.compile(optimizer=Adam(np.exp(-9)), loss=masked_multi_weighted_bce, metrics=[masked_weighted_accuracy])
    return model

def build_feature_names(genotypes):
    longest_gene_len = max(map(len, genotypes.iloc[0]))
    return [f"{locus}_{pos}" for locus in locus_order for pos in range(longest_gene_len)]


def encode_model_inputs(genotypes):
    one_hot = genotypes.reset_index(drop=True).apply(lambda column: column.map(get_one_hot))
    return create_X(one_hot.add_suffix("_one_hot"))


def save_ranked_shap(shap_values, genotypes, output_path):
    """Write shap_values/<DRUG>/ranked_shap.csv: every real (non-padding) position ranked by max |SHAP|.

    shap_values is (samples, loci * longest_gene_len, drugs), already |SHAP| summed over bases;
    feature index = locus_index * longest_gene_len + position (see build_feature_names).
    """
    longest = max(map(len, genotypes.iloc[0]))
    maximum = np.asarray(shap_values).max(axis=0)
    mean = np.asarray(shap_values).mean(axis=0)
    for i, drug in enumerate(drugs):
        frames = []
        for j, locus in enumerate(locus_order):
            length = int(genotypes[f"{locus}.fasta"].str.len().max())
            sl = slice(j * longest, j * longest + length)
            frames.append(pd.DataFrame({
                "gene": locus,
                "position": np.arange(length),
                "max_abs_shap": maximum[sl, i],
                "mean_abs_shap": mean[sl, i],
            }))
        ranked = pd.concat(frames, ignore_index=True).sort_values(
            "max_abs_shap", ascending=False, kind="stable")
        drug_dir = os.path.join(output_path, "shap_values", drug)
        os.makedirs(drug_dir, exist_ok=True)
        ranked.to_csv(os.path.join(drug_dir, "ranked_shap.csv"), index=False)
        print(f"Saved ranked SHAP for {drug}: {len(ranked)} positions", flush=True)


def run_cnn_with_shap(config):
    genotypes, phenotypes = load_and_filter_data(config)
    feature_names = build_feature_names(genotypes)

    print("Done building feature names.")

    # Load the model
    saved_model_path = config['saved_model_path']
    if os.path.isdir(saved_model_path):
        print("\nLoading model...")
        try:
            model = models.load_model(saved_model_path, custom_objects={
                'masked_weighted_accuracy': masked_weighted_accuracy,
                'masked_multi_weighted_bce': masked_multi_weighted_bce
            })
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {saved_model_path}: {e}")
    else:
        raise FileNotFoundError(f"Model directory not found: {saved_model_path}")
    print("Model loaded successfully.")


    # Optionally predict on entire data (debugging / inspection)
    # y_pred = model.predict(X_train)
    # print("Prediction complete. Now computing SHAP values...")


    # Compute SHAP values
    shap_values = compute_shap_values(
        model,
        genotypes,
        feature_names,
        is_deep_model=True,
        y_train=phenotypes,
        encode_samples=lambda indices: encode_model_inputs(genotypes.iloc[indices]),
        background_fraction=float(config.get("shap_background_fraction", 0.1)),
        max_background=int(config.get("shap_max_background", 160)),
        max_explain=int(config.get("shap_max_explain", 360)),
        seed=int(config.get("random_seed", 42)),
    )
    print("SHAP values shape:", shap_values.shape)
    save_ranked_shap(shap_values, genotypes, config["output_path"])

    # Analyze SHAP for each drug
    summary_rows = []
    for i, drug in enumerate(drugs):
        imp_feats, below_thresh_feats = get_imp_features_by_summary(
            shap_values, feature_names, drug_index=i)

        plot_shap_summary(shap_values, feature_names, config["output_path"], drug, drug_index=i)

        print(f"\nImportant features for {drug}: {imp_feats}")
        print(f"Top features below threshold for {drug}: {below_thresh_feats}")

        summary_rows.append({
            "Drug": drug,
            "Important_features": ", ".join(imp_feats),
            "Below_threshold_features": ", ".join(below_thresh_feats)
        })

    # Save and return summary
    imp_feature_summary_df = pd.DataFrame(summary_rows)
    return imp_feature_summary_df


def main():
    input_file = parse_arguments()
    config = load_config(input_file)
    output_dir = config['output_path']
    has_neg_strand = bool(config["has_neg_strand"])
    vcf_who_map_dir = config["WHO_VCF_mapped_dir"]
    model_type = config["model_type"]

    imp_feature_summary_df = run_cnn_with_shap(config)
    # ipdb.set_trace()

    for _, row in imp_feature_summary_df.iterrows():
        drug = row["Drug"]
        top_important_features = row["Important_features"].split(", ")
        two_most_important_below_threshold = row["Below_threshold_features"].split(", ")

        important_features = top_important_features + two_most_important_below_threshold

        get_confident_mutation_hits(
            vcf_who_map_dir, 
            important_features, 
            drug,
            output_path=output_dir,
            output_file_name=f"causal_variant_map_mar_{drug}.csv",
            embed_type="one_hot",
            has_neg_strand=has_neg_strand,
        )

if __name__ == "__main__":
    main()


# def compute_shap_values(model, X_train):
#     print("\nComputing SHAP values for CNN...")
#     # explainer = shap.Explainer(model, X_train)
#     # shap_values = explainer(X_train)
#     # return shap_values

#     # Make sure input matches model input shape
#     if len(X_train.shape) != 4:
#         raise ValueError(f"X_train must be 4D (batch, height, width, channels), but got {X_train.shape}")

#     # Select a small representative background for SHAP
#     background = X_train[np.random.choice(X_train.shape[0], size=min(100, X_train.shape[0]), replace=False)]

#     # Use DeepExplainer for CNN (Keras) model
#     # explainer = shap.DeepExplainer(model, background)
#     explainer = shap.GradientExplainer(model, background)

#     # Compute SHAP values on the same or subset of training data
#     shap_values = explainer.shap_values(X_train)

#     ipdb.set_trace()

#     return shap_values

# def get_imp_features_by_summary(shap_values, feature_names, drug_index, importance_pec_threshold=0.2, features_below_threshold=4):
#     # Collapse SHAP values across base channel (axis=1)
#     shap_array = np.abs(shap_values.values).sum(axis=1)[:, :, drug_index]  # shape: (samples, features)
#     importance = pd.Series(shap_array.mean(axis=0), index=feature_names)
#     importance_df = importance.sort_values(ascending=False).to_frame("mean_abs_shap")

#     total_importance = importance.sum()
#     mask = (importance / total_importance) > importance_pec_threshold
#     important_features = importance[mask].index.tolist()
#     two_most_important_below_threshold = importance[~mask].index[:features_below_threshold].tolist()

#     return important_features, two_most_important_below_threshold, importance_df

# def plot_shap_summary(shap_values, feature_names, output_dir, drug_name, drug_index):
#     print(f"Plotting SHAP summary for {drug_name}...")
#     shap_vals_for_drug = shap.Explanation(
#         values=shap_values.values[:, :, drug_index],
#         base_values=shap_values.base_values[:, drug_index],
#         data=shap_values.data,
#         feature_names=feature_names
#     )

#     plt.figure()
#     shap.plots.bar(shap_vals_for_drug, show=False)
#     os.makedirs(output_dir, exist_ok=True)
#     plt.savefig(os.path.join(output_dir, f"shap_summary_{drug_name}.png"), bbox_inches='tight')
#     plt.close()
