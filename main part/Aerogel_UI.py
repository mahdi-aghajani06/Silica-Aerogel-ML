import os
import joblib
import numpy as np
import pandas as pd
import Aerogel_ML as ml
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "aerogel_models.joblib")
if not os.path.exists(MODEL_FILE):
    print("\n========Model file not found! Please run Aerogel_ML.py first.========")
    exit()
bundle = joblib.load(MODEL_FILE)
bundle = joblib.load(MODEL_FILE)
direct_models = bundle["direct_models"]
design_models = bundle["design_models"]
grid = bundle["design_grid"]

def get_value(name, optional=False, max_value=None):
    while True:
        value = input(f"Enter {name}: ").strip()
        if optional and value == "":
            return np.nan
        if value == "":
            print("Invalid input.")
            continue
        try:
            number = float(value)
            if not np.isfinite(number) or number < 0:
                print("Invalid input.")
                continue
            if max_value is not None and number > max_value:
                print("Invalid input.")
                continue
            return number
        except ValueError:
            print("Invalid input.")

# Mode 1: Mechanical property prediction
def direct_prediction():
    print("\n--- INPUT PARAMETERS ---")
    values = {
        "grain_size": get_value("Grain size (um)"),
        "weight_pct": get_value("Aerogel weight (%)", max_value=100),
        "thermal_cond": get_value("Thermal conductivity"),
        "porosity": get_value("Porosity (%)", max_value=100),
        "contact_angle": get_value("Contact angle (optional)", True, 180),
        "youngs_modulus": get_value("Young modulus (MPa, optional)", True)
    }

    x =pd.DataFrame([values])
    features = ml.make_features(x)
    print("\n--- PREDICTED MECHANICAL PROPERTIES ---")

    try:
        for target,model in direct_models.items():
            prediction =model.predict(features)[0]
            print(f"{target}:{prediction:.3f}")
    except ValueError as e:
        print("\nPrediction could not be completed.")
        print("Check whether the saved model supports missing optional inputs.")
        print("Details:",e)

# Mode 2: Inverse design
def inverse_design():
    targets = {
        "max_load": get_value("Target maximum load (kN)"),
        "compressive": get_value("Target compressive stress (MPa)"),
        "yield_stress": get_value("Target yield stress (MPa, optional)", True)
    }

    # Remove optional missing target
    targets = {
        name: value 
        for name, value in targets.items()
        if not np.isnan(value)
    }
    # Predict properties for all design candidates
    x = np.column_stack([np.log1p(grid["grain_size"]),grid["weight_pct"]])
    predictions = {name: model.predict(x)for name, model in design_models.items()}
    # Keep hydrophobic candidates
    valid = predictions["contact_angle"] >= ml.MIN_CONTACT_ANGLE
    results = grid.loc[valid].copy()
    for name, values in predictions.items():
        results[name] = values[valid]

    # Calculate normalized prediction error
    error = np.zeros(len(results))
    for name, target in targets.items():
        error += (np.abs(results[name].values - target)/ max(abs(target), 1e-9))
    results["error"] = error / len(targets)

    # Select best candidates
    results = results.sort_values("error").head(1)
    if results.empty:
        print("\nNo candidate satisfies the constraints.")
        return

    # Display results
    output_columns = ["grain_size","weight_pct","thermal_cond","compressive","max_load","yield_stress","contact_angle"]
    output_columns = [col for col in output_columns if col in results.columns]
    print("\n--- BEST INVERSE DESIGN RESULTS ---")
    print(results[output_columns].to_string(index=False))

# Main user interface
def main():
    while True:
        print("\n===== AEROGEL PREDICTION SYSTEM =====")
        print("1. Mechanical property prediction")
        print("2. Aerogel Design prediction")
        print("0. Exit")
        choice = input("\nSelect mode: ").strip()
        if choice == "1":
            direct_prediction()
        elif choice == "2":
            inverse_design()
        elif choice == "0":
            print("\nSystem closed.")
            break
        else:
            print("Invalid selection.")
            
if __name__ == "__main__":
    main()
