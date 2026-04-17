import argparse
import sys
from pathlib import Path

import joblib
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.recipe_data import MacronutrientScaler
from models.mlp import MacronutrientMLP


TARGET_COLUMNS = ["calories", "carbohydrates_g", "fat_g", "protein_g"]
VECTORIZER_PATH = PROJECT_ROOT / "artifacts" / "vectorizers" / "tfidf_vectorizer_ingredients.pkl"
CHECKPOINT_PATH = (
    PROJECT_ROOT / "artifacts" / "checkpoints" / "macros_best_model_checkpoint_tfidf_ingreds_only.pth"
)


def _load_vectorizer(vectorizer_path: Path):
    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Missing TF-IDF vectorizer: {vectorizer_path}")
    return joblib.load(vectorizer_path)


def _load_checkpoint(checkpoint_path: Path):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def _infer_model_config(state_dict: dict, vectorizer_dim: int) -> dict:
    linear_layers = []

    for key, value in state_dict.items():
        if key == "scaler_params":
            continue
        if key.startswith("model.") and key.endswith(".weight"):
            parts = key.split(".")
            if len(parts) != 3:
                continue
            try:
                layer_index = int(parts[1])
            except ValueError:
                continue
            linear_layers.append((layer_index, key, value))

    if len(linear_layers) < 2:
        raise ValueError(
            "Checkpoint does not contain enough linear layer weights to reconstruct the MLP architecture."
        )

    linear_layers.sort(key=lambda item: item[0])

    first_index, first_key, first_weight = linear_layers[0]
    last_index, last_key, last_weight = linear_layers[-1]

    if first_weight.ndim != 2 or last_weight.ndim != 2:
        raise ValueError("Checkpoint linear layer weights must be 2D tensors.")

    input_dim = first_weight.shape[1]
    hidden_dim = first_weight.shape[0]
    output_dim = last_weight.shape[0]
    num_hidden_layers = len(linear_layers) - 1

    if input_dim != vectorizer_dim:
        raise ValueError(
            "Artifact mismatch: checkpoint input_dim does not match TF-IDF vectorizer width. "
            f"Checkpoint ({first_key}) expects {input_dim}, vectorizer outputs {vectorizer_dim}."
        )

    for layer_index, key, weight in linear_layers[:-1]:
        if weight.shape != (hidden_dim, hidden_dim) and layer_index != first_index:
            raise ValueError(
                "Checkpoint architecture is inconsistent with the expected MLP hidden layers. "
                f"Layer {key} has shape {tuple(weight.shape)}, expected ({hidden_dim}, {hidden_dim})."
            )

    if last_weight.shape[1] != hidden_dim:
        raise ValueError(
            "Checkpoint architecture is inconsistent with the expected MLP output layer. "
            f"Layer {last_key} has input width {last_weight.shape[1]}, expected {hidden_dim}."
        )

    return {
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "num_hidden_layers": num_hidden_layers,
        "output_dim": output_dim,
    }


def _build_scaler(state_dict: dict) -> MacronutrientScaler:
    scaler_params = state_dict.get("scaler_params")
    if scaler_params is None:
        raise ValueError("Checkpoint is missing 'scaler_params'; cannot de-normalize predictions.")

    missing_targets = [col for col in TARGET_COLUMNS if col not in scaler_params]
    if missing_targets:
        raise ValueError(
            "Checkpoint scaler params are incomplete. Missing targets: "
            + ", ".join(missing_targets)
        )

    scaler = MacronutrientScaler(TARGET_COLUMNS)
    scaler.params = scaler_params
    return scaler


def load_predictor():
    vectorizer = _load_vectorizer(VECTORIZER_PATH)
    vectorizer_dim = len(vectorizer.get_feature_names_out())

    state_dict = _load_checkpoint(CHECKPOINT_PATH)
    config = _infer_model_config(state_dict, vectorizer_dim)
    scaler = _build_scaler(state_dict)

    model_state = {k: v for k, v in state_dict.items() if k != "scaler_params"}
    model = MacronutrientMLP(
        input_dim=config["input_dim"],
        output_dim=config["output_dim"],
        hidden_dim=config["hidden_dim"],
        num_hidden_layers=config["num_hidden_layers"],
    )
    model.load_state_dict(model_state)
    model.eval()

    return vectorizer, model, scaler


def predict_macros(ingredients_text: str) -> dict:
    if not ingredients_text or not ingredients_text.strip():
        raise ValueError("Ingredients text must be a non-empty string.")

    vectorizer, model, scaler = load_predictor()

    features = vectorizer.transform([ingredients_text]).toarray()
    inputs = torch.tensor(features, dtype=torch.float32)

    with torch.no_grad():
        prediction_norm = model(inputs)

    prediction = scaler.inverse_transform_tensor(prediction_norm).squeeze(0).tolist()
    return dict(zip(TARGET_COLUMNS, prediction))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict recipe macronutrients from ingredients text using the saved TF-IDF + MLP artifacts."
    )
    parser.add_argument(
        "--ingredients",
        required=True,
        help="Ingredients text to score, for example: \"2 eggs, 1 tbsp butter, salt\"",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        predictions = predict_macros(args.ingredients)
    except Exception as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print(f"calories: {predictions['calories']:.1f}")
    print(f"carbohydrates_g: {predictions['carbohydrates_g']:.1f}")
    print(f"fat_g: {predictions['fat_g']:.1f}")
    print(f"protein_g: {predictions['protein_g']:.1f}")


if __name__ == "__main__":
    main()
