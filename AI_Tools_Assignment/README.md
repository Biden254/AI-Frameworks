# AI Tools & Frameworks Mastery — Practical, Theoretical, and Ethical Evaluation

## Project Overview
This assignment demonstrates mastery across key AI frameworks through theory, practical implementations, and ethical considerations. It includes:
- Classical ML with Scikit-learn on the Iris dataset
- Deep learning with TensorFlow (CNN on MNIST)
- NLP with spaCy (NER + simple sentiment)
- Ethical reflection and troubleshooting
- Optional Streamlit deployment for the MNIST model

## Frameworks Used
- TensorFlow, PyTorch (discussion), Scikit-learn, spaCy
- Supporting: NumPy, Pandas, Matplotlib, Seaborn, Streamlit

## Datasets
- Iris (Scikit-learn)
- MNIST (TensorFlow Keras datasets)
- Sample Amazon-style reviews (handcrafted list for demo)

## Files
- `theory_answers.md`
 - `AI_Tools_Assignment_fixed.ipynb`
- `app.py` (optional Streamlit deployment)
- `requirements.txt`
- `screenshots/`
  - `model_accuracy.png`
  - `confusion_matrix.png`
  - `sample_predictions.png`

## Model Performance Summary
- Decision Tree on Iris: high accuracy with clear class separation (see confusion matrix in `screenshots/confusion_matrix.png`).
- CNN on MNIST: test accuracy typically > 98% after a few epochs (see `screenshots/model_accuracy.png`). Sample predictions shown in `screenshots/sample_predictions.png`.

## Ethical Reflection Summary
- Datasets may encode historical or sampling biases (e.g., MNIST digit styles, review tone imbalance). Tools like TensorFlow Fairness Indicators and spaCy rule-based filters can surface disparities and enforce normalization or exclusions to mitigate bias.

## How to Run
1. Create a virtual environment (optional but recommended) and install requirements:
```
pip install -r AI_Tools_Assignment/requirements.txt
```
2. Launch the notebook:
```
jupyter notebook AI_Tools_Assignment/AI_Tools_Assignment_fixed.ipynb
```
3. Run all cells to train models and generate screenshots in `AI_Tools_Assignment/screenshots/`.

### Optional: Run the Streamlit App
1. Ensure you have a trained model file `AI_Tools_Assignment/mnist_cnn_model.h5` (produced by the notebook).
2. Start Streamlit:
```
streamlit run AI_Tools_Assignment/app.py
```
3. Upload or draw a digit to see the prediction.

## Screenshot Previews
- Model accuracy curve: `screenshots/model_accuracy.png`
- Confusion matrix (Iris): `screenshots/confusion_matrix.png`
- Sample predictions (MNIST): `screenshots/sample_predictions.png`
