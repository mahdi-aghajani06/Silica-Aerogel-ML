# Machine-Learning-Based Prediction and Design Optimization of Silica Aerogel Composites for Industrial Thermal Insulation

**Group Members**

- Mohammad Mahdi Aghajani
- Parsa Rafiei

## Data Sources

The project dataset was compiled from the following sources:

### Company Product Data Sheets

- Aspen Aerogels
- Armacell
- Enersens
- Guangdong Alison

### Mendeley Data

- *Silica Aerogel* — dataset attributed to Anh-Tuan Vu
- *Data for SiO2 Aerogel-Incorporated Geopolymer Insulation Materials*

### Research Article

- *open access articles about Aerogel, Aerogel composites, & industrial insulators.*
- *Silica Aerogels Having High Flexibility and Hydrophobicity Prepared by Sol-Gel Method* (paywalled article)

### Experimental Laboratory Data

- Dataset provided by Fanous Research and Innovation Center

**Download the Pre-trained Model:**

[Download aerogel_models.joblib (v1.0.0)](https://github.com/mahdi-aghajani06/Silica-Aerogel-ML/releases/tag/v1.0.0)

## 1. Project Overview

This project develops a machine-learning-based prediction and design system for aerogel-based insulating materials. The system uses material and structural parameters to predict selected mechanical properties. It also includes a design-search module that identifies promising combinations of grain size and aerogel weight percentage based on predicted material performance.

The project has two main functions:

1. **Direct property prediction:** estimates the mechanical properties of a material from its input characteristics.
2. **Target-based design search:** searches a predefined set of candidate designs and identifies the candidate whose predicted properties are closest to the user-specified targets, while applying a hydrophobicity constraint.

The models are implemented in Python using scikit-learn. The trained models and preprocessing information are saved in a Joblib file so that they can be reused by the user interface without training the models again.

## 2. Project Objectives

The main objectives are:

- Develop regression models to predict the mechanical behavior of aerogel-based materials.
- Use material composition and physical properties as model inputs.
- Compare Random Forest and Extra Trees regression models.
- Prepare the data by handling missing values, duplicate records, invalid values, and statistical outliers.
- Apply physical-consistency checks to reduce the influence of records that conflict with selected material relationships.
- Evaluate prediction performance using the coefficient of determination (R²), mean absolute error (MAE), and normalized MAE (MAE/mean).
- Build a candidate-design search procedure based on grain size and aerogel weight percentage.
- Identify Pareto-optimal designs that balance low thermal conductivity and high compressive stress.
- Provide a simple interactive, terminal-based interface for prediction and design search.

## 3. Dataset Description

The training program reads the following files from the same directory as `Aerogel_ML.py`:

- `aerogel_dataset.csv` — training dataset.
- `aerogel-test.csv` — separate test dataset used for final evaluation.

The training dataset contains records grouped by their origin. The code classifies records into the following categories:

- `real`: records identified as original data.
- `synth`: synthetic records.
- `contact_synth`: records identified by text referring to water contact angle.
- `full_synth_part`: records identified by text referring to an exception or partial synthetic data.
- `full_synth`: records identified as fully synthetic.

The origin of each record is used to assign a sample weight during model training. Original records receive the highest weight, while synthetic records receive lower weights. This reduces the influence of synthetic records relative to original records.

### 3.1 Input Features

The prediction models use six input features:

| Feature | Description |
|---|---|
| `grain_size` | Grain size (µm) |
| `weight_pct` | Aerogel weight percentage (%) |
| `youngs_modulus` | Young's modulus (MPa) |
| `porosity` | Porosity (%) |
| `contact_angle` | Water contact angle (degrees) |
| `thermal_cond` | Thermal conductivity (mW/m·K) |

### 3.2 Prediction Targets

The direct prediction models estimate three mechanical properties:

| Target | Description | Unit |
|---|---|---|
| `max_load` | Maximum load | kN |
| `compressive` | Compressive stress | MPa |
| `yield_stress` | Yield stress | MPa |

The design-search module predicts a wider set of properties, including thermal conductivity, compressive stress, Young's modulus, porosity, contact angle, pore width, maximum load, and yield stress.

### 3.3 Data Preparation

The data preparation procedure includes:

1. Renaming the original CSV columns to standardized feature names.
2. Identifying the origin category of each record.
3. Converting feature and target columns to numeric values.
4. Removing duplicate records.
5. Replacing selected physically invalid values with missing values. For example, non-positive values are treated as invalid for grain size, Young's modulus, maximum load, compressive stress, and yield stress. Contact angles outside 0–180 degrees are also treated as missing.
6. Removing records that exceed the permitted number of missing input or target values.
7. Applying statistical outlier limits based on the interquartile range (IQR).
8. Imputing missing input features using K-nearest-neighbors imputation (KNN).

The grain-size feature is transformed using `log1p` before it is supplied to the models. This transformation is reversed when values need to be reported in their original scale.

### 3.4 Physical Consistency Checks

In addition to statistical cleaning, the training data undergoes physical-consistency checks:

- **Stress-to-modulus consistency:** the ratio of compressive stress to Young's modulus is examined as a strain-related consistency measure.
- **Load-to-stress consistency:** the ratio of maximum load to compressive stress is examined as a cross-sectional-area-related consistency measure.
- **Yield-stress consistency:** yield stress values that exceed the compressive-stress-based tolerance are treated as doubtful and replaced with missing values.
- **Composition-group consistency:** selected properties are compared with records having similar aerogel weight percentages. Extreme values within sufficiently populated composition groups are treated as suspicious.

A robust z-score based on the median and median absolute deviation (MAD) is used for selected checks. The code also limits the share of records that can be flagged by these robust checks.

## 4. Proposed Method

The project follows a supervised regression approach. Separate models are trained for each prediction target.

### 4.1 Data Splitting and Evaluation

The code separates a portion of the original records for conformal calibration. The remaining original records are combined with the synthetic records and divided into training and validation subsets. The validation split is stratified by record origin.

The validation performance of the direct prediction models is evaluated on the real validation records. The separate `aerogel-test.csv` file is processed using preprocessing parameters learned from the training data and is used for test evaluation.

### 4.2 Regression Algorithms

Two tree-based ensemble regression algorithms are compared:

- **Random Forest Regressor (RF):** combines predictions from multiple decision trees.
- **Extra Trees Regressor (ET):** uses an ensemble of randomized decision trees.

Several configurations are compared by changing the number of trees and the minimum number of samples required at a leaf. The selected configuration is the one with the highest worst-case validation R² across the three prediction targets. In other words, the selection procedure focuses on the weakest-performing target rather than only the average score.

Sample weights are used during model fitting to give original and synthetic records different levels of influence.

### 4.3 Missing-Value Imputation and Preprocessing Consistency

KNN imputation is fitted on the training data. The learned imputer and scaling parameters are stored and reused when processing validation and test data. This prevents the test data from being used to fit a new imputer or determine new preprocessing statistics.

### 4.4 Model Evaluation Metrics

The code reports three evaluation metrics:

- **R² (coefficient of determination):** indicates how well the predictions explain the variation in the target values. Values closer to 1 indicate better fit.
- **MAE (mean absolute error):** represents the average absolute difference between actual and predicted values, in the target's original unit.
- **MAE/mean (%):** expresses MAE relative to the mean of the actual target values:

  `MAE/mean (%) = 100 × MAE / mean(actual values)`

This normalized measure makes the error easier to interpret relative to the scale of each target.

### 4.5 Conformal Calibration

The project uses a calibration dataset to calculate conformal error margins for predicted properties. For the design models, the code uses a 90% calibration level (`alpha = 0.10`). These margins are used conservatively when assessing candidate designs.

### 4.6 Candidate Design Search and Pareto Optimization

The design-search module uses two design variables:

- Grain size (`grain_size`)
- Aerogel weight percentage (`weight_pct`)

A grid of candidate combinations is generated using 60 grain-size values and 81 weight-percentage values, giving up to 4,860 candidate designs.

For each candidate, the design models predict several material properties. The search considers two competing objectives:

- Minimize thermal conductivity.
- Maximize compressive stress.

A hydrophobicity constraint is also applied: the calibrated lower estimate of the water contact angle must be at least 90 degrees.

The Pareto-front procedure identifies candidates for which no other candidate performs better in both objectives at the same time. A compromise design is then selected from the Pareto front using equally weighted normalized thermal and strength objectives.

The code also reports extreme designs and compares the selected design with the closest available real record in the dataset. This comparison provides a reference point; it does not constitute experimental validation of the proposed design.

## 5. Software Structure

The project contains two main Python programs:

| File | Role |
|---|---|
| `Aerogel_ML.py` | Loads and prepares the data, trains and evaluates models, performs design search, and saves the trained model package. |
| `Aerogel_UI.py` | Loads the saved model package and provides an interactive interface for prediction and target-based design search. |
| `aerogel_dataset.csv` | Training dataset required by `Aerogel_ML.py`. |
| `aerogel-test.csv` | Separate test dataset required by `Aerogel_ML.py`. |
| `aerogel_models.joblib` | Saved model package generated by `Aerogel_ML.py`. |

The model package stores the direct prediction models, design prediction models, preprocessing information, candidate design grid, and the names of the input and output variables.

## 6. How to Run the Project

### 6.1 Requirements

The project requires Python and the following libraries:

- NumPy
- Pandas
- scikit-learn
- Joblib

Install the required libraries using:

```bash
pip install numpy pandas scikit-learn joblib
```

### 6.2 Folder Organization

Place the following files in the same project folder:

```text
Aerogel_Project/
│
├── Aerogel_ML.py
├── Aerogel_UI.py
├── aerogel_dataset.csv
└── aerogel-test.csv
```

The files `aerogel_models.joblib` and `pareto.csv` are generated when the training program runs successfully.

### 6.3 Step 1 — Train and Save the Models

Open a terminal in the project folder and run:

```bash
python Aerogel_ML.py
```

This program prepares the data, performs physical and statistical cleaning, trains and compares the regression models, evaluates the selected models, performs the design search, and saves the results.

After successful execution, the following files are generated:

- `aerogel_models.joblib`
- `pareto.csv`

### 6.4 Step 2 — Run the Interactive Interface

After `aerogel_models.joblib` has been generated, run:

```bash
python Aerogel_UI.py
```

The interface provides the following options:

**Mode 1 — Mechanical Property Prediction**

The user enters the material input parameters. Some inputs are optional, as indicated by the program. The trained models then estimate maximum load, compressive stress, and yield stress.

**Mode 2 — Aerogel Design Search**

The user enters target values for maximum load and compressive stress. Yield stress can also be entered as an optional target. The program evaluates the candidate grid, applies the contact-angle constraint, calculates the normalized prediction error relative to the entered targets, and displays the best available candidate.

**Mode 0 — Exit**

Closes the interface.

Note: The interface depends on the saved `aerogel_models.joblib` file. Therefore, `Aerogel_ML.py` must be run successfully before `Aerogel_UI.py` is started. The two Python files and the saved model file should remain in the same folder.

## 7. Summary of Reported Results

The following values are from the reported project run associated with the current model workflow. They should be interpreted as computational results on the project's datasets, not as experimental validation of a manufactured material.

### 7.1 Data Preparation and Cleaning

In the reported run:

- Number of records after basic preparation: **2,858**
- Record categories:
  - Synthetic (`synth`): 1,659
  - Original (`real`): 462
  - Contact-angle synthetic (`contact_synth`): 376
  - Partially synthetic (`full_synth_part`): 210
  - Fully synthetic (`full_synth`): 151
- Records after physical cleaning: **2,207**
- Records after statistical outlier cleaning: **2,136**

### 7.2 Direct Prediction Test Results

| Prediction target | R² | MAE | MAE/mean |
|---|---:|---:|---:|
| Maximum Load | 0.730 | 1.605 | 19.5% |
| Compressive Stress | 0.724 | 6.507 | 18.4% |
| Yield Stress | 0.725 | 5.342 | 21.4% |

MAE is expressed in the unit of the corresponding target: kN for maximum load and MPa for compressive and yield stress.

### 7.3 Design Search Results

In the reported design-search run:

- Candidate designs evaluated: **4,860**
- Designs satisfying the implemented constraints: **4,860**
- Pareto-optimal designs: **22**

The design search balances lower thermal conductivity with higher compressive stress and applies a minimum water contact-angle constraint of 90 degrees.

The selected design and its predicted properties are printed by the program when it runs. The exact numerical design output should be taken from the output of the same code and dataset version used for the final submission.

## 8. Limitations and Considerations

- The quality of predictions depends on the coverage, consistency, and representativeness of the available dataset.
- Synthetic records are assigned lower sample weights, but they still contribute to model training.
- The reported metrics describe performance on the project's validation and test datasets; they do not prove that the same accuracy will be achieved in new laboratory experiments or industrial conditions.
- The design-search module is a model-based search over a predefined candidate grid. It does not physically manufacture or experimentally verify the suggested material.
- The Pareto front represents trade-offs between the two selected objectives; it does not imply that one candidate is best for every application.
- The closest-real-record comparison is a dataset-based reference and should not be interpreted as experimental confirmation.

## 9. Conclusion

This project presents a machine-learning workflow for predicting mechanical properties and exploring candidate designs for aerogel-based materials. The workflow combines data preparation, statistical and physical consistency checks, KNN imputation, Random Forest and Extra Trees regression, model evaluation, conformal calibration, and Pareto-based design search.

The final software is divided into a model-training program and an interactive user interface. This structure allows the models to be trained and saved once, then reused for direct property prediction and target-based design exploration.

## Acknowledgment

We would like to express our sincere gratitude to our course instructor, Dr. Darab for their guidance, constructive feedback, and support throughout the development of this project.
