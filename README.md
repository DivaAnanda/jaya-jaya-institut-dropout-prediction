# Jaya Jaya Institut: Student Dropout Early Warning System

Interactive Streamlit application for predicting student dropout risk and prioritizing early academic/financial interventions.

## Features
- **Prediksi Individu:** Simulate dropout probability for individual students with risk gauge, local feature contribution chart, and personalized advisor recommendations.
- **Early Warning Batch:** Score all 794 active `Enrolled` students from the Jaya Jaya Institut dataset or upload a custom CSV with interactive filtering and CSV export.
- **Model Metrics:** Tuned Logistic Regression (`ROC-AUC: 0.9770`, `PR-AUC: 0.9748`, `Accuracy: 92.70%`, `Recall: 92.61%`).

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
