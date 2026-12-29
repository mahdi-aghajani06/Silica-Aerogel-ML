import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import os
import joblib
BASE_DIR= os.path.dirname(os.path.abspath(__file__))
TRAIN_FILE=os.path.join(BASE_DIR, "aerogel_dataset.csv")
TEST_FILE=os.path.join(BASE_DIR, "aerogel-test.csv")
SEED =42
INPUTS =["grain_size","weight_pct","youngs_modulus","porosity","contact_angle","thermal_cond"]
TARGETS =["max_load","compressive","yield_stress"]

RENAME = {
"Grain Size_um": "grain_size",
"Aerogel Weight_pct": "weight_pct",
"Thermal Conductivity_mW/M.K": "thermal_cond",
"Youngs Modulus_MPa": "youngs_modulus",
"Pore Width_nm": "pore_width",
"Porosity_pct": "porosity",
"Water Contact Angle_deg": "contact_angle",
"Maximum Load_kN": "max_load",
"Compressive Stress_MPa": "compressive",
"Yield Stress_MPa": "yield_stress"
}

# Assign different weights to real and synthetic data
WEIGHT_SCHEMES =[{"real": 1.0,"contact_synth": 0.6, "synth": 0.4,"full_synth_part": 0.3,"full_synth": 0.2}]
MAX_MISSING_INPUTS =2
MAX_MISSING_TARGETS =1
IQR_FACTOR =3
R2_GOAL=0.85
YIELD_TOLERANCE = 1.05     
PHYS_Z_LIMIT = 5          
PHYS_MAX_SHARE = 0.03      
PHYS_MIN_GROUP = 8         

DESIGN_VARS = ["grain_size", "weight_pct"]          
DESIGN_OUTPUTS = ["thermal_cond", "compressive", "youngs_modulus", "porosity",
                  "contact_angle", "pore_width", "max_load", "yield_stress"]   
OBJ_MIN = "thermal_cond"   
OBJ_MAX = "compressive"    
W_THERMAL = 0.5            
W_STRENGTH = 0.5           
K_UNC = 1.0                
MIN_CONTACT_ANGLE = 90    
MIN_COMPRESSIVE = None     
GRID_GRAIN, GRID_WEIGHT = 60, 81                    
GRID_QUANTILES = (0.02, 0.98)                       

# Define different model configurations for comparison
ROUNDS =[("rf", 200, 3, 0), ("et", 200, 3, 0), ("rf", 300, 1, 0), ("et", 300, 1, 0), ("rf", 500, 2, 0), ("et", 500, 2, 0) ]

# Identify the origin of each dataset record
def origin_group(text):
    t =str(text).lower()
    if t.startswith("original"):return "real"
    if "water contact" in t:return "contact_synth"
    if "exept" in t or "except" in t:return "full_synth_part"
    if t.startswith("fully"):return "full_synth"
    return "synth"

# Apply logarithmic transformation to grain size
def to_model_space(x):
    x = x.copy()
    x["grain_size"] = np.log1p(x["grain_size"])
    return x

# Perform initial data preparation and validation
def prepare_raw(df):
    df = df.rename(columns=RENAME)
    df = df.rename(columns={df.columns[-1]: "origin"})
    df["origin"] = df["origin"].map(origin_group)
    num_cols = [c for c in RENAME.values() if c in df.columns]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    df = df.drop_duplicates()
    rounded = df[INPUTS + TARGETS].round(1)
    df = df[~rounded.duplicated()].copy()
    # Replace physically invalid values with missing values
    df.loc[df["porosity"] > 99.9, "porosity"] = np.nan
    df.loc[~df["contact_angle"].between(0, 180), "contact_angle"] = np.nan
    for c in ["grain_size", "youngs_modulus", "max_load", "compressive", "yield_stress"]:
        df.loc[df[c] <= 0, c] = np.nan
    # Remove records with too many missing values
    df = df[df[INPUTS].isna().sum(axis=1) <= MAX_MISSING_INPUTS]
    df = df[df[TARGETS].isna().sum(axis=1) <= MAX_MISSING_TARGETS]
    return df.reset_index(drop=True)

# Clean training data and fit the imputation parameters
def clean_train(df):
    report = {"rows_start": len(df)}
    df = df.copy()
    # Calculate acceptable value ranges using the IQR method
    bounds = {}
    for c in INPUTS + TARGETS:
        q1, q3 = df[c].quantile([0.25, 0.75])
        step = IQR_FACTOR * (q3 - q1)
        bounds[c] = (q1 - step, q3 + step)
    # Remove outliers from the training dataset
    keep = pd.Series(True, index=df.index)
    for c, (low, high) in bounds.items():
        keep &= df[c].isna() | df[c].between(low, high)
    df = df[keep].copy()
    report["after_outliers"] = len(df)
    # Scale features before applying KNN imputation
    x = to_model_space(df[INPUTS])
    mean, std = x.mean(), x.std().replace(0, 1)
    imputer = KNNImputer(n_neighbors=5)
    filled = imputer.fit_transform((x - mean) / std) * std.values + mean.values
    df[INPUTS] = filled
    # Reverse the logarithmic transformation
    df["grain_size"] = np.expm1(df["grain_size"])
    df["weight_pct"] = df["weight_pct"].clip(lower=0)
    report["rows_end"] = len(df)
    # Save training parameters for consistent test data processing
    pack = {"imputer": imputer, "mean": mean, "std": std, "bounds": bounds}
    return df.reset_index(drop=True), pack, report

# [NEW] Flag the most extreme values of a robust z-score, but never more than PHYS_MAX_SHARE of the rows
def strongest_flags(z, limit, share):
    z = z.abs()
    bad = (z > limit).fillna(False)
    cap = int(share * z.notna().sum())
    if bad.sum() > cap:                                     # too many flags -> keep only the most extreme ones
        bad = (z >= z.nlargest(cap).min()) if cap > 0 else bad & False
    return bad.fillna(False)

# [NEW] Physical cleaning of the TRAINING rows (all statistics come from the training rows only)
def physical_cleaning(df):
    report = {"rows_in": len(df)}
    df = df.copy()
    # 1) Hooke's law: compressive stress / modulus is the strain at failure, a material property -> must be consistent
    strain = np.log(df["compressive"] / df["youngs_modulus"])
    med = strain.median()
    bad_hooke = strongest_flags((strain - med) / (1.4826 * (strain - med).abs().median()), PHYS_Z_LIMIT, PHYS_MAX_SHARE)
    # 2) max_load / compressive is the specimen cross-section area -> must be consistent
    area = np.log(df["max_load"] / df["compressive"])
    med = area.median()
    bad_area = strongest_flags((area - med) / (1.4826 * (area - med).abs().median()), PHYS_Z_LIMIT, PHYS_MAX_SHARE)
    report["hooke_rows_removed"] = int((bad_hooke & ~bad_area).sum())
    report["area_rows_removed"] = int(bad_area.sum())
    df = df[~(bad_hooke | bad_area)].copy()
    # 3) the ultimate (compressive) stress cannot be clearly smaller than the yield stress -> yield value is doubtful
    bad = df["yield_stress"] > YIELD_TOLERANCE * df["compressive"]
    df.loc[bad, "yield_stress"] = np.nan
    report["yield_values_removed"] = int(bad.sum())
    # 4) composition rule: the properties are governed by the aerogel content, so they must agree
    #    with the other rows of the SAME weight % (a global IQR check cannot see such errors)
    group = df["weight_pct"].round(0)
    size = group.map(group.value_counts())
    n_values = 0
    for c in ["youngs_modulus", "thermal_cond", "compressive"]:
        v = np.log(df[c].where(df[c] > 0))
        med = v.groupby(group).transform("median")
        mad = 1.4826 * (v - med).abs().groupby(group).transform("median")
        z = ((v - med) / mad.where(mad > 0)).where(size >= PHYS_MIN_GROUP)
        bad = strongest_flags(z, PHYS_Z_LIMIT, PHYS_MAX_SHARE)
        df.loc[bad, c] = np.nan
        n_values += int(bad.sum())
    report["composition_values_removed"] = n_values
    # removed values count as missing -> apply the same missing-value limits as in prepare_raw
    df = df[df[INPUTS].isna().sum(axis=1) <= MAX_MISSING_INPUTS]
    df = df[df[TARGETS].isna().sum(axis=1) <= MAX_MISSING_TARGETS]
    report["rows_out"] = len(df)
    return df.reset_index(drop=True), report

# Apply training-based cleaning parameters to validation and test data
def clean_eval(df, pack):
    df = df.copy()
    num_cols = [c for c in RENAME.values() if c in df.columns]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    # Handle invalid physical values
    df.loc[df["porosity"] > 97, "porosity"] = np.nan
    df.loc[~df["contact_angle"].between(80, 180), "contact_angle"] = np.nan
    for c in ["grain_size", "youngs_modulus", "max_load", "compressive", "yield_stress"]:
        df.loc[df[c] <= 0, c] = np.nan
    df = df[df[INPUTS].isna().sum(axis=1) <= MAX_MISSING_INPUTS].copy()
    # Replace outliers using the bounds learned from training data
    for c in INPUTS:
        low, high = pack["bounds"][c]
        df.loc[~df[c].between(low, high), c] = np.nan
    # Impute missing values without fitting again
    x = to_model_space(df[INPUTS])
    scaled = (x - pack["mean"]) / pack["std"]
    filled = pack["imputer"].transform(scaled) * pack["std"].values + pack["mean"].values
    df[INPUTS] = filled
    df["grain_size"] = np.expm1(df["grain_size"])
    df["weight_pct"] = df["weight_pct"].clip(lower=0)
    return df.reset_index(drop=True)

# Convert input features into the format required by ML models
def make_features(df):
    return to_model_space(df[INPUTS]).values

# Train a separate regression model for each target
def fit_models(df, weights_map, kind, n_trees, min_leaf):
    cls = RandomForestRegressor if kind == "rf" else ExtraTreesRegressor
    models = {}
    x_all = make_features(df)  # [OPT] computed once instead of once per target
    for t in TARGETS:
        mask = df[t].notna().values
        rows = df[mask]
        m = cls(n_estimators=n_trees, min_samples_leaf=min_leaf, random_state=SEED, n_jobs=-1)
        # Use sample weights to reduce the influence of synthetic records
        m.fit(x_all[mask], rows[t].values, sample_weight=rows["origin"].map(weights_map).values)
        models[t] = m
    return models

# Evaluate model performance using R2, MAE and normalized MAE
def score(models, df):
    out = {}
    x_all = make_features(df)
    for t in TARGETS:
        mask = df[t].notna().values
        pred = models[t].predict(x_all[mask])
        y = df[t].values[mask]
        out[t] = (r2_score(y, pred), mean_absolute_error(y, pred), 100 * np.mean(np.abs(y - pred)) / np.mean(y))
    return out

def conformal_calibration(models, calibration_data, feature_func, targets, alpha=0.10):
    q_values = {}
    for target in targets:
        valid = calibration_data[calibration_data[target].notna()].copy()
        if len(valid) == 0:
            q_values[target] = np.inf
            continue
        predictions = models[target].predict(feature_func(valid))
        errors = np.sort(np.abs(valid[target].to_numpy() - predictions))
        n = len(errors)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        q_values[target] = errors[k - 1] if k <= n else np.inf
    return q_values

# Find the lowest R2 score among all prediction targets
def worst_r2(res):
    return min(v[0] for v in res.values())

# Display evaluation results in a readable format
def show(title, res):
    print(f"\n{title}")
    for t, (r2, mae, pct) in res.items():
        print(f"  {t:13s} R2 = {r2:6.3f}   MAE = {mae:7.3f}   MAE/mean = {pct:5.1f}%")

# Design variables -> model features (grain size in log scale, like in the rest of the code)
def design_features(df):
    x = df[DESIGN_VARS].copy()
    x["grain_size"] = np.log1p(x["grain_size"])
    return x.values

# One model for every property of a design (thermal conductivity, strength, modulus, porosity, ...)
def fit_design_models(df, weights_map, kind, n_trees, min_leaf):
    cls = RandomForestRegressor if kind == "rf" else ExtraTreesRegressor
    models = {}
    for t in DESIGN_OUTPUTS:
        rows = df[df[t].notna()]
        m = cls(n_estimators=n_trees, min_samples_leaf=max(min_leaf, 3), random_state=SEED, n_jobs=-1)
        m.fit(design_features(rows), rows[t].values, sample_weight=rows["origin"].map(weights_map).values)
        models[t] = m
    return models

# Mean and spread of the individual trees = prediction and its uncertainty
def predict_with_spread(model, x):
    x = np.ascontiguousarray(x, dtype=np.float32)   
    per_tree = np.stack([tree.predict(x, check_input=False) for tree in model.estimators_])
    return per_tree.mean(axis=0), per_tree.std(axis=0)

# All (grain size, weight %) combinations the optimizer may choose from
def candidate_grid(df):
    lo_g, hi_g = df["grain_size"].quantile(GRID_QUANTILES)
    lo_w, hi_w = df["weight_pct"].quantile(GRID_QUANTILES)
    grains = np.exp(np.linspace(np.log(lo_g), np.log(hi_g), GRID_GRAIN))
    weights = np.linspace(max(3, lo_w), hi_w, GRID_WEIGHT)
    gg, ww = np.meshgrid(grains, weights)
    return pd.DataFrame({"grain_size": gg.ravel(), "weight_pct": ww.ravel()})

# Pareto front: designs that no other design beats in BOTH objectives
def pareto_front(f_min, f_max):
    order = np.lexsort((-f_max, f_min))          
    keep, best = [], -np.inf
    for i in order:
        if f_max[i] > best:
            keep.append(i)
            best = f_max[i]
    return np.array(keep)

# Print one design with all learned properties
def show_design(title, grid_row, pred, i, spread=None):
    print(f"\n{title}")
    print(f"  grain_size      = {grid_row['grain_size']:9.1f} um")
    print(f"  weight_pct      = {grid_row['weight_pct']:9.2f} %")
    for t in DESIGN_OUTPUTS:
        extra = f" +/- {spread[t][i]:.1f}" if spread is not None and t in spread else ""
        print(f"  {t:15s} = {pred[t][i]:9.2f}{extra}")

def design_stage(train, val, config, calibration):
    kind, n_trees, leaf, w_id = config
    wmap = WEIGHT_SCHEMES[w_id]
    n_trees = min(n_trees, 200)  # [OPT] two design variables only -> 200 trees are enough

    # 1) how well do the design models learn each property? (fit on train, judged on real validation rows)
    check = fit_design_models(train, wmap, kind, n_trees, leaf)
    real = val[val["origin"] == "real"]
    print("\nDesign models, quality on real validation rows:")
    for t in DESIGN_OUTPUTS:
        m = real[t].notna().values
        print(f"  {t:15s} R2 = {r2_score(real[t][m], check[t].predict(design_features(real)[m])):6.3f}")

    # 2) final design models: learn from ALL cleaned rows
    data = pd.concat([train, val], ignore_index=True)
    models = fit_design_models(data, wmap, kind, n_trees, leaf)
    design_q = conformal_calibration(models, calibration, design_features, DESIGN_OUTPUTS, alpha=0.10)
    print("\nDesign model conformal calibration (90% intervals):")
    for target, q in design_q.items():
        print(f"  {target:15s} q = {q:.3f}")

    # 3) evaluate every candidate design
    grid = candidate_grid(data)
    X = design_features(grid)
    pred = {t: models[t].predict(X) for t in DESIGN_OUTPUTS}
    mu_min, sd_min = predict_with_spread(models[OBJ_MIN], X)
    mu_max, sd_max = predict_with_spread(models[OBJ_MAX], X)
    f_min = mu_min + design_q[OBJ_MIN]
    f_max = mu_max - design_q[OBJ_MAX]
    spread = {OBJ_MIN: sd_min, OBJ_MAX: sd_max}

    # 4) keep only allowed designs
    ok = np.ones(len(grid), dtype=bool)
    if MIN_CONTACT_ANGLE is not None:
        ok &= pred["contact_angle"] - design_q["contact_angle"] >= MIN_CONTACT_ANGLE
    if MIN_COMPRESSIVE is not None:
        ok &= f_max >= MIN_COMPRESSIVE
    idx = np.where(ok)[0]
    if len(idx) == 0:
        print("\nNo design satisfies the constraints. Relax MIN_CONTACT_ANGLE / MIN_COMPRESSIVE.")
        return None, None, models, data
    print(f"\nDesigns searched: {len(grid)} | allowed by the constraints: {len(idx)}")

    # 5) Pareto front and the best compromise
    front = idx[pareto_front(f_min[idx], f_max[idx])]
    n_min = (f_min[front] - f_min[front].min()) / max(np.ptp(f_min[front]), 1e-9)      # 0 = best insulation
    n_max = (f_max[front].max() - f_max[front]) / max(np.ptp(f_max[front]), 1e-9)      # 0 = best strength
    best_i = front[np.argmin(np.sqrt(W_THERMAL * n_min ** 2 + W_STRENGTH * n_max ** 2))]
    show_design("BEST COMPROMISE DESIGN (optimal answer):", grid.iloc[best_i], pred, best_i, spread)
    show_design("Extreme 1: lowest thermal conductivity", grid.iloc[front[0]], pred, front[0], spread)
    show_design("Extreme 2: highest compressive stress", grid.iloc[front[-1]], pred, front[-1], spread)
    print(f"\nPareto front: {len(front)} designs; thermal conductivity {f_min[front].min():.1f} - {f_min[front].max():.1f}, "
          f"compressive stress {f_max[front].min():.1f} - {f_max[front].max():.1f}")

    # 6) reality check: closest REAL record to the chosen design
    real_all = data[data["origin"] == "real"]
    cols = pd.DataFrame({"g": np.log1p(real_all["grain_size"]), "w": real_all["weight_pct"]})
    sd = cols.std()
    d = (((cols["g"] - np.log1p(grid.iloc[best_i]["grain_size"])) / sd["g"]) ** 2
         + ((cols["w"] - grid.iloc[best_i]["weight_pct"]) / sd["w"]) ** 2)
    near = real_all.loc[d.idxmin()]
    print(f"\nClosest real record: grain_size = {near['grain_size']:.1f}, weight_pct = {near['weight_pct']:.2f}, "
          f"thermal_cond = {near['thermal_cond']:.1f}, compressive = {near['compressive']:.1f}")

    table = grid.copy()
    for t in DESIGN_OUTPUTS:
        table[t] = pred[t]
    return table.iloc[front].reset_index(drop=True), table.iloc[best_i],models,data

def main():
    # Load and prepare the training dataset
    raw_train = prepare_raw(pd.read_csv(TRAIN_FILE))
    print("Rows after basic preparation:", len(raw_train))
    print("Row types:", raw_train["origin"].value_counts().to_dict())
    # Reserve 20% of real records for conformal calibration only
    real_raw = raw_train[raw_train["origin"] == "real"]
    synthetic_raw = raw_train[raw_train["origin"] != "real"]
    calib_raw, real_model_raw = train_test_split(real_raw, test_size=0.8, random_state=SEED)
    model_raw = pd.concat([real_model_raw, synthetic_raw], ignore_index=True)
    train_raw, val_raw = train_test_split(model_raw, test_size=0.2, random_state=SEED, stratify=model_raw["origin"])
    train_raw, rep_phys = physical_cleaning(train_raw)  # [NEW]
    print("Physical cleaning report:", rep_phys)  # [NEW]
    train, pack, rep = clean_train(train_raw)
    print("Cleaning report:", rep)
    calibration = clean_eval(calib_raw, pack)
    # Evaluate only on real validation records
    val =clean_eval(val_raw, pack)
    val_real= val[val["origin"] =="real"].copy( )
    # Load and preprocess the independent test dataset
    test_raw= pd.read_csv(TEST_FILE).rename(columns=RENAME)
    test =clean_eval (test_raw,pack)
    # Compare different model configurations
    best = None
    for i, (kind, n_trees, leaf, w_id) in enumerate(ROUNDS, 1):
        models = fit_models(train, WEIGHT_SCHEMES[w_id], kind, n_trees, leaf)
        res = score(models, val_real)
        print(f"round {i}: {kind} trees={n_trees} leaf={leaf} weights#{w_id}-> worst val R2= {worst_r2(res):.3f}")
        # Keep the configuration with the best worst-case R2 score
        if best is None or worst_r2(res)>worst_r2(best[1] ) :
            best = ((kind, n_trees, leaf, w_id),res)
            best_models = models  
        if worst_r2(res) >= R2_GOAL:
            print("goal reached, loop stopped.")
            break
    # Display the best validation results
    show ("Best validation result (real rows):",best[1])
    kind,n_trees,leaf, w_id=best[0]
    # The selected configuration was already fitted on the same data in its round -> reuse it (identical result, no refit)
    final = best_models
    # Evaluate the final models on the independent test dataset
    test_res=score(final,test)
    show("TEST file result:", test_res)

    # Learn all properties of a design and search for the optimal one
    pareto, best_design,design_models,design_data = design_stage(train, val, best[0], calibration)
    pareto.to_csv(os.path.join(BASE_DIR, "pareto.csv"), index=False)
    bundle = {
    "direct_models": final,
    "design_models": design_models,
    "pack": pack,
    "design_grid": candidate_grid(design_data),
    "inputs": INPUTS,
    "targets": TARGETS,
    "design_vars": DESIGN_VARS,
    "design_outputs": DESIGN_OUTPUTS
    }
    joblib.dump(bundle,os.path.join(BASE_DIR, "aerogel_models.joblib"))
    print("\nAll models saved successfully!")

    # Optional: Save cleaned data, trained models and test predictions
    # train.to_csv(os.path.join(BASE_DIR, "aerogel_cleaned.csv"), index=False)
if __name__ == "__main__":
    main()
