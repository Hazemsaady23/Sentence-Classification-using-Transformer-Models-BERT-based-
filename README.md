# 🧠 Sentence Classification using Transformer Models

## 📚 Project Overview
This project uses a **Transformer-based model (e.g., BERT, DistilBERT)** to classify sentences into different categories such as *positive/negative*, *topic-based*, or *intent-based*.  
The model is fine-tuned using the **Hugging Face Transformers** library and trained on a labeled text dataset for high-performance NLP classification.

---

## 🎯 Objectives
- Fine-tune a pre-trained **Transformer** model for sentence classification.
- Tokenize text data using the **Hugging Face Tokenizer**.
- Compare performance metrics such as **accuracy**, **precision**, and **F1-score**.
- Save and test the model on unseen text.

---

## ⚙️ Tech Stack
| Category | Tools |
|-----------|-------|
| Language | Python 3.11 |
| Libraries | `transformers`, `datasets`, `torch`, `scikit-learn`, `numpy`, `pandas` |
| Model | `bert-base-uncased` / `distilbert-base-uncased` |
| Environment | Jupyter Notebook / VS Code |

---

## 📂 Project Structure
Sentence-Classification-Transformer/
│
├── Sentence_Classification.ipynb # Main notebook (model training + evaluation)
├── requirements.txt # Dependencies
├── README.md # Project overview

---

## 🧩 Workflow
1. **Dataset Loading** – Load labeled text dataset (e.g., sentiment, intent, or topic classification).
2. **Tokenization** – Convert raw text to token IDs using a BERT tokenizer.
3. **Model Fine-Tuning** – Fine-tune a pre-trained transformer (`bert-base-uncased`).
4. **Evaluation** – Evaluate the model on test data with metrics:
   - Accuracy  
   - Precision  
   - Recall  
   - F1-score
5. **Inference** – Predict classes for new sentences.

---

## 📈 Results
| Model | Accuracy | F1 Score | Notes |
|--------|-----------|----------|--------|
| DistilBERT | ~0.92 | ~0.90 | Lightweight and efficient |
| BERT | ~0.94 | ~0.92 | Best performance |

---

## 🧠 Example Inference
```python
from transformers import pipeline

classifier = pipeline("text-classification", model="YOUR_FINETUNED_MODEL_PATH")

result = classifier("I absolutely loved this movie!")
print(result)
# [{'label': 'POSITIVE', 'score': 0.98}]
