# SecureText: Text Based Spam Detection

A production-oriented Natural Language Processing (NLP) project for binary spam and scam detection using **DistilBERT**. The model is fine-tuned on a large, heterogeneous dataset composed of phishing emails, SMS spam, financial scam messages, and adversarial scam examples to classify text as either **SAFE** or **SCAM**.

The project focuses on building a reusable text classification model that can be integrated into larger cybersecurity, email filtering, messaging, or fraud detection systems.

---

# Features

- Fine-tuned **DistilBERT** for binary text classification
- Multi-source dataset integration
- Automatic dataset cleaning and preprocessing
- English language filtering
- Train / Validation / Test dataset generation
- Hugging Face compatible model export
- Comprehensive model evaluation
- Confusion matrix generation
- Classification report generation
- JSON metric export
- Modular and extensible project structure

---

# Problem Statement

Online communication platforms are increasingly targeted by spam campaigns, phishing attacks, financial fraud, and socially engineered scam messages. Traditional keyword-based filters often fail to detect modern scams that employ natural language variations or adversarial wording.

This project addresses the problem by leveraging transformer-based language models to learn semantic representations of scam and legitimate messages, allowing the classifier to generalize beyond simple keyword matching.

The final model predicts whether a given text message belongs to one of two classes:

- **SAFE**
- **SCAM**

---

# Dataset

The training dataset is constructed by merging multiple publicly available datasets to improve diversity and generalization.

## Sources

### 1. Phishing Email Dataset

Contains phishing and legitimate emails collected from multiple benchmark datasets including:

- Enron
- Ling
- CEAS
- Nazario
- Nigerian Fraud
- SpamAssassin

Used Fields

- text_combined
- label

Approximately **82,500** emails.

---

### 2. SMS Spam Dataset

Contains labeled SMS messages.

Used Fields

- text
- target

Approximately **10,000** SMS messages.

---

### 3. Financial Scam Dataset

Contains real-world financial scam and legitimate messages collected from users.

Only English messages are retained.

Used Fields

- message
- label

Approximately **500** English messages.

---

### 4. Adversarial Scam Dataset

Contains scam messages intentionally modified to evade detection together with legitimate messages.

Used Fields

- Text
- Label
- Type

Approximately **1,200** samples.

---

# Dataset Processing Pipeline

The raw datasets undergo several preprocessing steps before training.

## Standardization

Different datasets use different schemas.

Each dataset is converted into the common format:

| Column | Description |
|---------|-------------|
| message | Input text |
| label | Binary class (0 = SAFE, 1 = SCAM) |
| source | Dataset origin |
| category | Scam category (if available) |

---

## Cleaning

The preprocessing pipeline performs:

- lowercasing
- whitespace normalization
- URL removal
- email removal
- phone number masking
- duplicate removal
- empty message removal
- very short message filtering
- language filtering

---

## Dataset Split

After preprocessing:

| Dataset | Samples |
|----------|---------:|
| Total | 89,049 |
| Train | 62,334 |
| Validation | 13,357 |
| Test | 13,358 |

---

# Model Architecture

The project uses

**DistilBERT Base Uncased**

Characteristics

- 6 Transformer Encoder Layers
- Hidden Size: 768
- 12 Attention Heads
- Approximately 67 Million Parameters

The pretrained language model is fine-tuned using supervised learning for binary sequence classification.

---

# Training Configuration

| Parameter | Value |
|-----------|------:|
| Model | DistilBERT Base Uncased |
| Task | Binary Text Classification |
| Classes | SAFE / SCAM |
| Max Sequence Length | 128 |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epochs | 5 |
| Weight Decay | 0.01 |
| Early Stopping | Enabled |

---

# Evaluation Results

Performance on the held-out test dataset:

| Metric | Score |
|---------|-------:|
| Accuracy | **99.15%** |
| Precision | **99.21%** |
| Recall | **99.06%** |
| F1 Score | **99.14%** |
| ROC-AUC | **99.96%** |

---

# Confusion Matrix

The confusion matrix generated during evaluation is available at:

```
outputs/plots/confusion_matrix.png
```

Summary:

| | Predicted SAFE | Predicted SCAM |
|---|---:|---:|
| Actual SAFE | 6704 | 52 |
| Actual SCAM | 62 | 6540 |

Only **114** incorrect predictions were made over **13,358** unseen test samples.

---

# Project Structure

```
nlp_spam/
│
├── data/
│   ├── raw/
│   └── final/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── models/
│   └── best_model/
│
├── outputs/
│   ├── metrics/
│   ├── plots/
│   └── reports/
│
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── src/
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

# Training Pipeline

The complete workflow is:

```
Raw Datasets
      │
      ▼
Dataset Loaders
      │
      ▼
Schema Standardization
      │
      ▼
Cleaning & Language Filtering
      │
      ▼
Dataset Merge
      │
      ▼
Train / Validation / Test Split
      │
      ▼
Tokenization
      │
      ▼
DistilBERT Fine-tuning
      │
      ▼
Model Evaluation
      │
      ▼
Export Trained Model
```

---

# Running the Project

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 2. Prepare the Dataset

```bash
python -m scripts.prepare_data
```

---

## 3. Train the Model

```bash
python -m scripts.train
```

---

## 4. Evaluate

```bash
python -m scripts.evaluate
```

---

## 5. Run Inference

```bash
python -m scripts.predict
```

---

# Model Output

The trained model is exported in Hugging Face format.

```
models/best_model/
```

The exported model can be loaded using:

```python
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("models/best_model")

model = AutoModelForSequenceClassification.from_pretrained(
    "models/best_model"
)
```

---

# Applications

The trained model can be integrated into:

- Email spam filters
- SMS scam detection systems
- Banking fraud monitoring
- Customer support systems
- Messaging applications
- Browser security extensions
- Cybersecurity platforms
- AI-powered phishing detection pipelines

---

# Future Improvements

Potential enhancements include:

- Multi-class scam categorization
- Multilingual support
- URL and attachment feature fusion
- Near-duplicate dataset filtering
- Cross-dataset evaluation
- Knowledge distillation for edge deployment
- Quantized inference for mobile devices
- Real-time API deployment using FastAPI

---

# License

This project is intended for research and educational purposes. Please review the licenses of the individual datasets before using the model for commercial applications.
