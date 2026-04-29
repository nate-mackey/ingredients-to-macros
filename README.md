# Recipe Macronutrient Prediction from Ingredients

### An Exploration of Text Representations for Structured Regression Tasks

## Overview

This project explores the problem of predicting a recipe’s **macronutrient composition**—calories, carbohydrates, fat, and protein—directly from its ingredient list using machine learning.

The core focus is not just prediction performance, but understanding how different text representations behave in a **structured numerical prediction setting**.

Two embedding strategies are compared:

* **TF-IDF** (frequency-based representation)
* **BERT (`bert-base-uncased`)** (contextual embedding)

**Key Result:**
TF-IDF achieved lower validation error than BERT for this task, despite being significantly simpler.

---

## Example Prediction

**Input ingredients**

2 teaspoons olive oil, 1 onion (diced), 1 green bell pepper (diced),
3 jalapeño peppers (sliced), 1 lb extra lean ground beef, garlic,
seasoned salt, chili powder, oregano, cumin, ...

### Predicted vs Actual Macronutrients

| Macronutrient | Predicted | Actual |
| ------------- | --------- | ------ |
| Calories      | **329**   | 337    |
| Carbs (g)     | **17.5**  | 30.4   |
| Fat (g)       | **18.6**  | 13.9   |
| Protein (g)   | **21.7**  | 23.5   |

---

## ⚠️ Limitations and Observations

While the model achieves reasonable validation error, qualitative testing reveals important limitations.

For example:

```
Input: "1 egg"
Predicted calories: 234.6

Input: "2 eggs"
Predicted calories: 60.3
```

The model fails to capture basic **quantity scaling**, and predictions may not align with real-world nutritional values for simple inputs.

### Key Insight

This behavior highlights a fundamental limitation:

> Standard text embeddings (especially TF-IDF) do not encode structured relationships such as quantity, units, or compositional reasoning.

Even though TF-IDF performs well on aggregate metrics, it struggles with:

* numeric reasoning (e.g., "1" vs "2")
* unit interpretation ("tbsp", "grams")
* additive composition of ingredients

This demonstrates the gap between **text-based representations** and **structured prediction tasks**.

---

## 🚀 Quick Start (Inference)

This repo includes a saved TF-IDF vectorizer and trained MLP checkpoint for reproducible inference.

### Install

```bash
git clone https://github.com/<your-username>/recipe-macros-mlp.git
cd recipe-macros-mlp
pip install -r requirements.txt
```

---

### Option 1 — CLI Inference

Run prediction directly from the command line:

```bash
python scripts/predict_macros.py --ingredients "2 eggs, butter, salt"
```

Example output:

```
calories: 198.4
carbohydrates_g: 2.1
fat_g: 15.3
protein_g: 11.8
```

---

### Option 2 — API Inference (FastAPI)

Run the local API server:

```bash
uvicorn api.app:app --reload
```

Open the interactive docs:

```
http://127.0.0.1:8000/docs
```

Use the `POST /predict` endpoint with:

```json
{
  "ingredients": "chicken breast, rice, broccoli, olive oil"
}
```

Example response:

```json
{
  "ingredients": "chicken breast, rice, broccoli, olive oil",
  "prediction": {
    "calories": 512.3,
    "carbohydrates_g": 42.1,
    "fat_g": 18.7,
    "protein_g": 39.4
  }
}
```

> Note: The API uses the same TF-IDF vectorizer and trained model as the CLI. Predictions are approximate and intended for analysis, not real-world nutritional use.


---

## Approach

### Data

* Shengtao Recipes dataset (~32k samples)
* Outlier filtering:

  * calories ≤ 750
  * servings ≤ 50
* Targets normalized using min-max scaling

### Model

A multi-output MLP regression model:

* 3 hidden layers
* 512 units per layer
* ReLU activations
* Adam optimizer
* MSE loss
* Early stopping
* Hyperparameter tuning via Optuna

### Embeddings

* **TF-IDF**: sparse bag-of-words representation
* **BERT**: dense contextual embeddings (`bert-base-uncased`)

---

## Results

The TF-IDF + MLP model achieved the lowest validation error, outperforming both
a naive baseline and a BERT-based embedding approach.

![Model Comparison](images/model_comparison.png)

Validation MSE (targets normalized to [0,1]):

| Model               | Best Val MSE |
| ------------------- | ------------ |
| Naive Mean Baseline | 0.0195       |
| BERT + MLP          | 0.0125       |
| **TF-IDF + MLP**    | **0.0118**   |

**Observation:**
For this structured regression task, TF-IDF slightly outperformed BERT while requiring far less computation.

---

## Notebook (Experiments & Training)

The original experimentation and training workflow is provided in:

```
notebooks/macros_baseline_mlp.ipynb
```

This notebook includes:

* data preprocessing
* embedding generation (TF-IDF and BERT)
* model training and evaluation
* experiment comparisons

---

## Engineering Highlights

* Modular preprocessing and embedding pipeline
* Multi-output regression in PyTorch
* Artifact-based inference (vectorizer + checkpoint)
* CLI-based prediction script for reproducibility
* Custom scaler with tensor-compatible inverse transforms

---

## Context

This project was originally developed as part of a broader multi-modal system:

```
Image → Recipe → Ingredients → Macronutrients
```

This repository focuses specifically on the final stage:
**ingredients → macronutrient prediction**

---

## License

MIT License
