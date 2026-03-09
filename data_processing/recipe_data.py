"""
Data loading + feature generation utilities for the Shengtao recipe dataset.

This module provides:
- Loading/cleaning of the Shengtao recipe dataframe from Hugging Face
- Embedding generation (TF-IDF or BERT) added to the dataframe in-place
- A PyTorch Dataset wrapper for recipe-embedding -> macro regression
- A scaler utility for normalizing/de-normalizing macronutrient targets

This module does NOT include:
- Model training loops
- Evaluation/metrics/reporting
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def default_artifact_dir() -> Path:
    # .../data_processing
    data_processing_dir = Path(__file__).resolve().parent
    repo_root = data_processing_dir.parent
    return repo_root / "artifacts"


def load_shengtao_recipe_df():
    """
    Load, clean, and preprocess the Shengtao dataset.

    Returns:
        pd.DataFrame: The cleaned and preprocessed dataset with selected columns.
    """
    # Load the dataset
    df = pd.read_csv("hf://datasets/Shengtao/recipe/recipe.csv")

    # Remove rows with missing values in specified columns
    df_cleaned = df.dropna(
        subset=[
            "title",
            "ingredients",
            "calories",
            "carbohydrates_g",
            "fat_g",
            "protein_g",
        ]
    )

    # Remove outliers based on calorie and serving thresholds
    df_cleaned = df_cleaned[df_cleaned["calories"] <= 750]
    df_cleaned = df_cleaned[df_cleaned["servings"] <= 50]

    # Actually, why don't we just calculate calories directly from the macros? Perhaps more accurate?
    df_cleaned["calories_from_macros"] = (
        (df_cleaned["carbohydrates_g"] * 4)
        + (df_cleaned["protein_g"] * 4)
        + (df_cleaned["fat_g"] * 9)
    )

    # Combine title and ingredients for embeddings
    df_cleaned["combined_recipe"] = (
        df_cleaned["title"] + " " + df_cleaned["ingredients"]
    )

    # Select only the necessary columns
    final_dataset = df_cleaned[
        [
            "title",
            "ingredients",
            "calories",
            "calories_from_macros",
            "carbohydrates_g",
            "fat_g",
            "protein_g",
            "combined_recipe",
            "image",
        ]
    ].copy()

    return final_dataset


def add_embeddings(
    df,
    method,
    *,
    bert_model: str = "bert-base-uncased",
    batch_size: int = 32,
    device: str = "cuda",
    artifact_dir: str | Path | None = None,
    include_title: bool = False,
):
    """
    Add embeddings to the DataFrame based on the specified method.

    Modifies the input DataFrame in-place by adding embedding columns.

    Args:
        df (pd.DataFrame): The DataFrame to modify (passed by reference).
        method (str): The embedding method to use ("tfidf" or "bert").
        bert_model (str): Pretrained BERT model name (used if method="bert").
        batch_size (int): Number of rows to process at a time (used if method="bert").
        device (str): The device to use ("cuda" or "cpu") for BERT embeddings.
        artifact_dir (str | Path | None): Directory to save embedding artifacts
            (e.g., TF-IDF vectorizers). If None, defaults to the repository's
            "artifacts" directory.
        include_title (bool): If True and method="tfidf", also generates
            "embeddings_title_ingredients" using the combined title + ingredients
            text and saves a separate TF-IDF vectorizer for that feature space.

    Returns:
        None
    """
    if method == "tfidf":
        out_dir = Path(artifact_dir) if artifact_dir is not None else default_artifact_dir()
        _add_tfidf_embeddings(df, out_dir=out_dir, include_title=include_title)

    elif method == "bert":
        _add_bert_embeddings(
            df,
            bert_model=bert_model,
            batch_size=batch_size,
            device=device,
        )

    else:
        raise ValueError("Invalid method specified. Use 'tfidf' or 'bert'.")


def _add_tfidf_embeddings(df, *, out_dir: Path, include_title: bool):
    """
    Internal helper: generate TF-IDF embeddings and save the fitted vectorizers.

    Always generates:
      - df["embeddings_ingredients"] from df["ingredients"]

    Optionally generates:
      - df["embeddings_title_ingredients"] from df["combined_recipe"]
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving TF-IDF artifacts to: {out_dir.resolve()}")

    # ---- Ingredients-only TF-IDF ----
    tfidf_vec_ing = TfidfVectorizer(stop_words="english", max_features=10000)
    x_ing = tfidf_vec_ing.fit_transform(df["ingredients"])
    df["embeddings_ingredients"] = list(x_ing.toarray())

    ing_vec_path = out_dir / "tfidf_vectorizer_ingredients.pkl"
    joblib.dump(tfidf_vec_ing, ing_vec_path)
    print(f"Saved TF-IDF vectorizer to: {ing_vec_path.resolve()}")

    # ---- Optional: Title + Ingredients TF-IDF ----
    if include_title:
        tfidf_vec_title_ing = TfidfVectorizer(stop_words="english", max_features=10000)
        x_title_ing = tfidf_vec_title_ing.fit_transform(df["combined_recipe"])
        df["embeddings_title_ingredients"] = list(x_title_ing.toarray())

        title_ing_vec_path = out_dir / "tfidf_vectorizer_title_ingredients.pkl"
        joblib.dump(tfidf_vec_title_ing, title_ing_vec_path)
        print(f"Saved TF-IDF vectorizer to: {title_ing_vec_path.resolve()}")


def _add_bert_embeddings(df, *, bert_model: str, batch_size: int, device: str):
    """
    Internal helper: generate BERT embeddings.

    Generates:
      - df["embeddings_title_ingredients"] from df["combined_recipe"]
      - df["embeddings_ingredients"] from df["ingredients"]
    """
    # Resolve device safely
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    tokenizer = AutoTokenizer.from_pretrained(bert_model)
    model = AutoModel.from_pretrained(bert_model)

    model.to(device)
    model.eval()

    if device == "cuda":
        print(f"Adding Embeddings on GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Adding Embeddings on CPU.")

    embeddings_title_ingredients = []
    embeddings_ingredients = []

    for start_idx in tqdm(
        range(0, len(df), batch_size),
        desc="Generating BERT embeddings",
    ):
        end_idx = start_idx + batch_size

        batch_title_ingredients = df["combined_recipe"].iloc[start_idx:end_idx].tolist()
        batch_ingredients = df["ingredients"].iloc[start_idx:end_idx].tolist()

        inputs_title_ingredients = tokenizer(
            batch_title_ingredients,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        inputs_ingredients = tokenizer(
            batch_ingredients,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        with torch.no_grad():
            # Generate embeddings for "title + ingredients"
            outputs_title_ingredients = model(**inputs_title_ingredients)
            batch_embeddings_title_ingredients = outputs_title_ingredients.last_hidden_state.mean(dim=1)
            embeddings_title_ingredients.extend(batch_embeddings_title_ingredients.cpu().numpy())

            # Generate embeddings for "ingredients"
            outputs_ingredients = model(**inputs_ingredients)
            batch_embeddings_ingredients = outputs_ingredients.last_hidden_state.mean(dim=1)
            embeddings_ingredients.extend(batch_embeddings_ingredients.cpu().numpy())

    df["embeddings_title_ingredients"] = embeddings_title_ingredients
    df["embeddings_ingredients"] = embeddings_ingredients


class IngredientsToMacrosDataset(Dataset):
    def __init__(self, df, macronutrient_columns, use_title_embeddings: bool = False):
        """
        Dataset wrapper for recipe embeddings -> macronutrient regression.

        Args:
            df (pd.DataFrame): DataFrame containing embeddings and labels.
            macronutrient_columns (list[str]): Column names for macronutrient labels.
            use_title_embeddings (bool): If True, use 'embeddings_title_ingredients' as input.
                If False, use 'embeddings_ingredients' as input.
        """
        self.df = df.reset_index(drop=True)
        self.macronutrient_columns = macronutrient_columns
        self.use_title_embeddings = use_title_embeddings

        self.embedding_col = (
            "embeddings_title_ingredients"
            if self.use_title_embeddings
            else "embeddings_ingredients"
        )

        if self.embedding_col not in self.df.columns:
            raise ValueError(
                f"Missing required column '{self.embedding_col}'. "
                f"If you are using TF-IDF and want title embeddings, regenerate embeddings with "
                f"add_embeddings(..., method='tfidf', include_title=True)."
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        recipe = row["title"]
        ingredients = row["ingredients"]

        inputs = torch.tensor(row[self.embedding_col], dtype=torch.float32)
        labels = torch.tensor(
            row[self.macronutrient_columns].values.astype(np.float32),
            dtype=torch.float32,
        )

        return inputs, labels, recipe, ingredients


class MacronutrientScaler:
    def __init__(self, macronutrient_columns):
        self.macronutrient_columns = macronutrient_columns
        self.params = {}  # Dictionary to store scaling parameters for each column

    def fit(self, df):
        """Compute min and max for each macronutrient column."""
        for col in self.macronutrient_columns:
            self.params[col] = {
                "min": df[col].min(),
                "max": df[col].max(),
            }

    def transform(self, df):
        """Normalize macronutrient columns in the DataFrame."""
        df_norm = df.copy()
        for col in self.macronutrient_columns:
            df_norm[col] = (
                (df[col] - self.params[col]["min"])
                / (self.params[col]["max"] - self.params[col]["min"])
            )
        return df_norm

    def inverse_transform(self, df_normed):
        """De-normalize macronutrient columns in the DataFrame."""
        df_original = df_normed.copy()
        for col in self.macronutrient_columns:
            df_original[col] = (
                df_normed[col]
                * (self.params[col]["max"] - self.params[col]["min"])
                + self.params[col]["min"]
            )
        return df_original

    def inverse_transform_tensor(self, tensor_batch):
        """
        De-normalize a batch of tensors. Each tensor has an entry for each macronutrient in order.

        Args:
            tensor_batch (torch.Tensor): Batch of tensors of shape (batch_size, num_macronutrients).

        Returns:
            torch.Tensor: De-normalized tensor batch of the same shape.
        """
        tensor_batch = tensor_batch.clone()  # Avoid modifying the input tensor
        for i, col in enumerate(self.macronutrient_columns):
            min_value = self.params[col]["min"]
            max_value = self.params[col]["max"]
            tensor_batch[:, i] = (
                tensor_batch[:, i] * (max_value - min_value)
                + min_value
            )
        return tensor_batch