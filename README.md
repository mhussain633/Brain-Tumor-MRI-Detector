# NeuroScan AI: Brain Tumor MRI Detector

Streamlit app that classifies brain MRI images into glioma, meningioma, pituitary tumor or no tumor,
with confidence scores, an occlusion heatmap, batch CSV report, training metrics and a chatbot.

> Educational project only. Not a medical device and not a diagnosis.

## Files
| File | Source |
|---|---|
| `app.py`, `requirements.txt`, `.streamlit/config.toml` | this repo |
| `brain_tumor_model.keras`, `class_names.json` | Kaggle output (required) |
| `training_history.json`, `classification_report.txt`, `brain_tumor_predictions.csv` | Kaggle output (optional) |

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy
1. Push all files to a GitHub repo.
2. On share.streamlit.io create an app from the repo with main file `app.py` (Python 3.12).
3. Optional AI chatbot: add `GROQ_API_KEY = "your-key"` in the app's Secrets. Never commit the key.
