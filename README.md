# Drought Intelligence Dashboard

## Run
1. Keep the trained model artifacts in `outputs/`:
   - `drought_model.pkl`
   - `model_artifacts.json`
2. Install packages: `pip install -r requirements.txt`
3. Start the app: `streamlit run app.py`

## Six dashboard sections
1. Overview Dashboard
2. Drought Prediction
3. Risk Analysis
4. Crop Recommendation
5. Agricultural Actions
6. Model Performance

## Important
This app uses the existing model and `model_artifacts.json` created by the training notebook.
Do not rename or omit those artifacts. Add the training diagnostic PNG files to the repository
if you want them displayed in Model Performance.

The SPI_3_Month value remains the training-data rainfall z-score proxy from the original app,
not the official Standardized Precipitation Index. Perfect evaluation scores should be checked
for data leakage and train/test contamination before being presented as research results.
