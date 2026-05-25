# SMS Spam Detection

A beginner machine learning project that detects spam SMS messages using **Naive Bayes** and **KNN** classifiers.

## What This Project Does

This project trains a model to read an SMS message and decide:
- **Ham** — a normal, legitimate message
- **Spam** — an unwanted or fraudulent message

## Project Structure

```
sms-spam-detection/
│
├── data/
│   └── spam.csv              # SMS Spam Collection dataset
│
├── notebook.ipynb            # Main Jupyter Notebook
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── .gitignore                # Files to ignore in Git
```

## Dataset

We use the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).

- **5,572 SMS messages** (after deduplication: ~5,157)
- **Labels:** `ham` (not spam) and `spam`
- **Class split:** ~87% ham, ~13% spam

## Steps in the Notebook

1. **Import Libraries** — pandas, sklearn, nltk, matplotlib
2. **Load & Explore Data** — check shape, nulls, class balance
3. **Preprocess Text** — remove punctuation, stopwords, apply stemming
4. **Split Data** — 80% train / 20% test (split BEFORE vectorizing)
5. **Bag of Words** — convert text to numbers with CountVectorizer
6. **Train Naive Bayes** — fit and evaluate
7. **Train KNN** — fit and evaluate
8. **Compare Models** — accuracy, precision, recall, F1
9. **Predict New Messages** — test on custom SMS inputs


## Results

| Model | Accuracy | Spam F1 |
|---|---|---|
| Naive Bayes | ~98% | ~95% |
| KNN | ~91% | ~59% |

Naive Bayes is clearly the better choice for text classification.

## Key Learning: No Data Leakage

The most important rule in this project:

> **Always split your data BEFORE fitting the vectorizer.**

If you fit `CountVectorizer` on the full dataset before splitting, your model secretly learns from test data — giving you inflated accuracy scores that won't hold up in the real world.

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- nltk
- matplotlib, seaborn
- Jupyter Notebook
