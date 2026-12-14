
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


app = FastAPI(title="Customer Feedback Sentiment API")

# Load model only once when the application starts

model_path = "output/distilbert_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(
    model_path
)

model.eval()


class Feedback(BaseModel):

    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def check_text(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be empty")
        return value


@app.get("/")
def home():
    return {"message": "Customer Feedback API is running"}


@app.post("/predict")
def predict(feedback: Feedback):

    inputs = tokenizer(
        feedback.text,
        return_tensors="pt",
        truncation=True,
        max_length=64
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    confidence, predicted_class = torch.max(
        probabilities, dim=1
    )

    label = model.config.id2label[
        predicted_class.item()
    ]

    return {
        "text": feedback.text,
        "label": label,
        "confidence": round(confidence.item(), 4)
    }
