import pandas as pd
import numpy as np
import joblib
import shap

# Load model + preprocessor + data
model = joblib.load("wqi_xgb_pipeline.pkl")
label_encoder = joblib.load("label_encoder.pkl")
df = pd.read_pickle("processed_dataset_WQ.pkl")

# Feature engineering
def engineer_features(df):
    df = df.copy()
    df["sample_date"] = pd.to_datetime(df["sample_date"], errors="coerce")
    df["Month"] = df["sample_date"].dt.month
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["DO_Temp_Ratio"] = df["DissolvedOxygen_mg/L"] / (df["WaterTemperature_°C"] + 1)
    df["sample_depth_meter"] = df["sample_depth_meter"].fillna(0)
    return df

df_eng = engineer_features(df)

NUMERIC_FEATURES = [
    "DissolvedOxygen_mg/L", "pH_pH units", "Turbidity_NTU",
    "SpecificConductance_µS/cm", "WaterTemperature_°C",
    "sample_depth_meter", "DO_Temp_Ratio",
    "latitude", "longitude", "Month_sin", "Month_cos"
]
CATEGORICAL_FEATURES = ["station_type"]

X = df_eng[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

preprocessor = model.named_steps["preprocessor"]
xgb_model = model.named_steps["clf"]

X_transformed = preprocessor.transform(X)

# Get feature names
num_feats = preprocessor.transformers_[0][2]
cat_encoder = preprocessor.transformers_[1][1].named_steps['encoder']
cat_feats = cat_encoder.get_feature_names_out(preprocessor.transformers_[1][2])
all_features = np.concatenate([num_feats, cat_feats])

# Compute SHAP (TreeExplainer)
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_transformed)

# Save everything
joblib.dump({
    "X_transformed": X_transformed,
    "shap_values": shap_values,
    "feature_names": all_features,
    "expected_value": explainer.expected_value
}, "shap_precomputed.pkl")

print("SHAP precomputed and saved successfully!")
