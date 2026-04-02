import numpy as np

CHANNELS = [
    'elevation_mean', 'slope_mean',
    'wind_u', 'wind_v',
    'hydric_stress',
    'solar_risk',
    'CLC_current_forest_proportion', 
    'CLC_current_scrub_proportion',
    'FWI', 'NDVI',
    'dist_to_roads_mean'
]
FEATURE_VARS = CHANNELS + ['Fire_Mask_T0']

# Load the saved SHAP values or we just need to re-run the explanation on 1 sample.
# Since it takes a minute, let's just re-run explain_swinv2_shap.py but add a print statement to the existing file.
