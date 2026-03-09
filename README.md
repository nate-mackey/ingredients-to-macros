# Recipe Macronutrient Prediction from Ingredients
### Comparing TF-IDF and BERT Embeddings for Multi-Output Regression

## Overview

This project predicts a recipe’s **calories, carbohydrates, fat, and protein**
directly from its ingredient list using a neural network regressor.

Two embedding strategies are compared:

- **TF-IDF** (frequency-based)
- **BERT (`bert-base-uncased`)** (contextual)

**Result:** TF-IDF achieved lower validation MSE than BERT on this structured nutritional prediction task.

---

## Example Prediction (Test Set)

**Input ingredients**

2 teaspoons olive oil, 1 onion (diced), 1 green bell pepper (diced),  
3 jalapeño peppers (sliced), 1 lb extra lean ground beef, garlic,  
seasoned salt, chili powder, oregano, cumin, ...

*Ingredient list truncated for readability.*

### Predicted vs Actual Macronutrients

| Macronutrient | Predicted | Actual |
|---------------|-----------|--------|
| Calories | **329** | 337 |
| Carbs (g) | **17.5** | 30.4 |
| Fat (g) | **18.6** | 13.9 |
| Protein (g) | **21.7** | 23.5 |

---

# 🚀 Quick Start

*This repo includes the saved TF-IDF vectorizer and best TF-IDF model checkpoint used by the notebook for reproducible inference without retraining.*

## 1. Clone the repository

    git clone https://github.com/<your-username>/recipe-macros-mlp.git
    cd recipe-macros-mlp

## 2. (Optional) Create a virtual environment

    python -m venv venv
    source venv/bin/activate      # macOS / Linux
    venv\Scripts\activate         # Windows

## 3. Install dependencies

    pip install -r requirements.txt

## 4. Launch the notebook

    jupyter notebook

Open:

    notebooks/macros-baseline-mlp.ipynb

With default settings:

    embedding_method = "tfidf"
    use_title_embeddings = False

Click **Run → Run All**.

---

## ⚠️ Using BERT

If you switch to:

    embedding_method = "bert"

Generating embeddings from scratch is computationally expensive.

To save time (**recommended**):

- Download the precomputed embeddings file (link inside notebook)

---

# Dataset

- Shengtao Recipes (~32k samples)
- Outlier filtering:
  - calories ≤ 750
  - servings ≤ 50
- Targets min-max normalized to prevent scale imbalance

---

# Model

Both embedding types feed into the same MLP:

- 3 hidden layers
- 512 units per layer
- ReLU activations
- Adam optimizer
- MSE loss
- Early stopping
- Hyperparameter tuning via Optuna

---

## Results

The TF-IDF + MLP model achieved the lowest validation error, outperforming both
a naive baseline and a BERT-based embedding approach.

![Model Comparison](images/model_comparison.png)



Validation MSE (targets normalized to [0,1]):

| Model                | Best Val MSE |
|----------------------|--------------|
| Naive Mean Baseline  | 0.0195       |
| BERT + MLP           | 0.0125       |
| **TF-IDF + MLP**     | **0.0118**   |

**Observation:**  
For this structured prediction task, TF-IDF slightly outperformed BERT while requiring far less computation.

**Key Insight:**  
Simple frequency-based representations can outperform large language model embeddings on structured numerical prediction tasks.

---

# Engineering Highlights

- Modular embedding pipeline (TF-IDF or BERT)
- GPU-compatible batched BERT inference
- Custom PyTorch Dataset class
- Reusable min-max scaler supporting tensor-based inverse transforms
- Clear separation of preprocessing, embedding, and modeling

---

# Context

This module was originally developed as part of a larger multi-modal pipeline:

Image → Recipe → Ingredients → Macronutrients

This repository focuses exclusively on the final regression component.

## License

MIT License