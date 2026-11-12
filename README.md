# ML-Based Drip Irrigation System Using IoT

A machine learning model that decides whether a crop field needs irrigation, based on soil and weather sensor readings. The model is a logistic regression classifier trained on a 2019–2020 field datasheet collected for an IoT-based drip irrigation project.

## Features

- Predicts irrigation need (`1` = irrigate, `0` = no irrigation) from four sensor readings
- Reports accuracy and a per-class classification report on a held-out test set
- Outputs class probabilities for any single reading
- Saves the trained model and scaler for reuse

## Inputs

| Feature            | Description                          |
|--------------------|--------------------------------------|
| `Soil Moisture`    | Soil moisture reading                |
| `Soil Temperature` | Soil temperature                     |
| `Temperature`      | Air temperature                      |
| `Humidity`         | Relative humidity                    |

The target is `Irrigation(Y/N)`.

## Project structure

```
.
├── main.py                  # Load data, train, evaluate, predict, save model
├── data/
│   └── Project_datasheet_2019-2020.xlsx
├── tests/
│   └── test_pipeline.py     # Unit tests
├── models/                  # Generated model artifacts (git-ignored)
├── requirements.txt
└── requirements-dev.txt
```

## Setup

Requires Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Train the model, print evaluation metrics, run an example prediction, and save the artifacts:

```bash
python main.py
```

Example output:

```
Model trained successfully
Accuracy: 0.9666666666666667
...
Prediction: 0
Probability [no irrigation, irrigation]: [9.9965e-01 3.4963e-04]
Saved model and scaler to models/
```

To predict for your own reading from Python:

```python
import joblib
import pandas as pd

model = joblib.load("models/irrigation_model.pkl")
scaler = joblib.load("models/scaler.pkl")

reading = pd.DataFrame(
    [[120, 24, 33, 45]],  # Soil Moisture, Soil Temperature, Temperature, Humidity
    columns=["Soil Moisture", "Soil Temperature", "Temperature", "Humidity"],
)
print(model.predict(scaler.transform(reading)))
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

## Dataset

The dataset is `data/Project_datasheet_2019-2020.xlsx`. Columns beyond the first seven are unnamed side tables and are ignored during loading. Rows with missing values in the features or target are dropped, leaving 150 usable records.

## Notes

- The model is evaluated with a stratified 80/20 train/test split (`random_state=42`).
- With only 150 records, the reported metrics are indicative rather than conclusive. Class `1` (irrigate) has just 5 test samples.

## Acknowledgements

Dataset originally hosted by the GCEK IoT Community: https://github.com/GCEKIoTCommunity/Irrigation-Dataset
