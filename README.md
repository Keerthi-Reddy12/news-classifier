# Cozy News Classifier (El Clasificador Diario)

A Flask-based NLP web application that classifies news headlines and descriptions into four categories using TF-IDF feature extraction and a Linear SVM model trained on the AG News dataset.

## Categories
- **World**
- **Sports**
- **Business**
- **Sci/Tech**

## Features
- Real-time news topic classification via a clean web interface
- Cozy newspaper-café themed UI built with HTML/CSS and Flask
- Pre-trained scikit-learn pipeline (`TfidfVectorizer` + `LinearSVC`) saved with `joblib`
- Text preprocessing with lowercasing, null handling, and regex cleaning

## Project Structure
```text
news-classifier/
├── data/
│   ├── train.csv
│   └── test.csv
├── static/
│   └── news.jpg
├── templates/
│   └── index.html
├── ag_news_classifier.joblib
├── app.py
├── requirements.txt
└── .gitignore