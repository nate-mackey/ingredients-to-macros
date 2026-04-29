from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from scripts.predict_macros import predict_macros as run_prediction

app = FastAPI(title="Ingredients to Macros API")


class PredictionRequest(BaseModel):
    ingredients: str


@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        prediction = run_prediction(request.ingredients)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction artifacts could not be loaded: {exc}",
        ) from exc

    return {
        "ingredients": request.ingredients,
        "prediction": prediction,
    }
