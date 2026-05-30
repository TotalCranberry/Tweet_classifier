# Tweet Classifier - Personal Health Mentions

## Overview
This project classifies tweets containing personal health mentions using deep learning models (LSTM and Bidirectional LSTM). The classifier distinguishes between tweets that mention specific medications/health conditions and those that don't.

## Dataset
- **Training Data**: 9,991 tweets
- **Test Data**: 3,331 tweets
- **Features**: Tweet text
- **Target**: Binary label (0: No health mention, 1: Contains health mention)

## Models

### 1. LSTM Model
- Architecture: Embedding → LSTM → Dense (Sigmoid)
- Embedding Dimension: 32
- LSTM Output: 128
- **Test Accuracy**: 81.93%

### 2. Bidirectional LSTM Model
- Architecture: Embedding → SpatialDropout1D → Bidirectional LSTM → Dense (Sigmoid)
- Embedding Dimension: 32
- LSTM Output: 128 (256 total with bidirectional)
- **Test Accuracy**: 81.03%

## Preprocessing Steps
1. Remove HTML tags
2. Remove non-alphabetic characters
3. Remove English stop words
4. Convert to lowercase
5. Tokenize and pad sequences (max length: 16)

## Files Generated
- `models/LSTM.h5` - Best LSTM model
- `models/BI-LSTM.h5` - Best Bidirectional LSTM model

## Key Results
- **LSTM Performance**: 2,729/3,331 correct predictions (81.93% accuracy)
- **Bi-LSTM Performance**: 2,699/3,331 correct predictions (81.03% accuracy)
- Maximum tweet length (mean): 16 words
- Total vocabulary size: 12,868 words

## Usage
```python
# Load and preprocess data
# Train models with 5 epochs
# Evaluate on test set
# Models saved for inference
```

## Dependencies
- pandas, numpy
- nltk (stopwords)
- tensorflow/keras
- scikit-learn

## Notes
- The Bi-LSTM model includes dropout for regularization
- Both models use Adam optimizer with binary cross-entropy loss
- Models are monitored for accuracy during training with best model checkpointing
