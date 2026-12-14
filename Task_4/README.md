Task 4 - Transformers and FastAPI
Objective

To fine-tune DistilBERT for customer feedback sentiment classification and serve predictions using FastAPI.

Technologies Used
Python
PyTorch
Hugging Face Transformers
FastAPI
Scikit-learn
Concepts Covered
BERT Tokenizer
Sentiment Analysis Pipeline
Named Entity Recognition
DistilBERT Fine-tuning
Trainer API
Model Evaluation
FastAPI Deployment
Model Results
Metric	TF-IDF	DistilBERT
Accuracy	1.00	1.00
Macro F1	1.00	1.00
Training Time	0.097 sec	75.898 sec
Inference Time	0.000217 sec	0.010939 sec

Dataset: 360 synthetic customer feedback texts.

FastAPI

Run the API:

bash
uvicorn app:app --reload


Open:

text
http://127.0.0.1:8000/docs


Endpoint: POST /predict

Example response:

json
{
  "text": "I really love this product",
  "label": "positive",
  "confidence": 0.932
}


Empty text returns HTTP 422.

BERT vs GPT
BERT uses an encoder architecture.
BERT understands context from both directions.
GPT uses a decoder architecture.
GPT is mainly designed for text generation.
BERT is suitable for customer feedback classification.
Conclusion

Successfully fine-tuned DistilBERT and deployed a sentiment prediction API using FastAPI. Tested successful predictions and empty input validation.