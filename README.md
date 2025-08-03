# Spam Detection Model

A machine learning project for spam detection supporting both English and Roman Urdu text classification.

## Project Overview

This project contains trained spam detection models that can classify text messages as spam or legitimate (ham). It includes models for both English and Roman Urdu languages.

## Files Description

- `spam_detection_api.py` - Main API file for spam detection
- `best_spam_classifier.pkl` - Trained English spam classifier model (180MB)
- `roman_urdu_spam_classifier.pkl` - Trained Roman Urdu spam classifier model (151MB)
- `feature_selector.pkl` - Feature selector for English model
- `roman_urdu_feature_selector.pkl` - Feature selector for Roman Urdu model
- `roman_urdu_tfidf_vectorizer.pkl` - TF-IDF vectorizer for Roman Urdu model
- `requirements.txt` - Python dependencies

## Installation

1. Clone the repository:
```bash
git clone https://github.com/kumailx051/spamModel.git
cd spamModel
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the spam detection API:
```bash
python spam_detection_api.py
```

## Large Files

This project uses Git LFS (Large File Storage) to handle large model files. Make sure you have Git LFS installed:
```bash
git lfs install
```

## Models

- **English Spam Classifier**: Trained model for English text spam detection
- **Roman Urdu Spam Classifier**: Specialized model for Roman Urdu text spam detection

## Requirements

See `requirements.txt` for the complete list of Python dependencies.
