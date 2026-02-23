# kaggle-store-sales

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-red?logo=xgboost&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

Time series forecasting pipeline for predicting daily store sales using the [Kaggle Store Sales competition](https://www.kaggle.com/c/store-sales-time-series-forecasting) dataset (Corporacion Favorita, Ecuador).

---

## Aim of this project

Build a complete ML pipeline that covers feature engineering, preprocessing, time series cross-validation, model training, and submission generation for the Kaggle Store Sales competition.

Models evaluated: XGBoost (tree), XGBoost Linear, XGBoost Fast.

---

## Project Structure

```
kaggle-store-sales/
|
├── DATA/
│   ├── train.csv
│   ├── test.csv
│   ├── stores.csv
│   ├── oil.csv
│   ├── holidays_events.csv
│   └── transactions.csv
|
├── outputs/
│   ├── models/         # Saved models (.pkl)
│   ├── plots/          # EDA plots (.png)
│   └── submission/     # Kaggle submission (.csv)
|
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── features.py
│   └── models.py
|
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/moralesgomez-dev/kaggle-store-sales.git
cd kaggle-store-sales
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Mac/Linux
.\.venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the data

Download the dataset from the [Kaggle competition page](https://www.kaggle.com/c/store-sales-time-series-forecasting/data) and place all CSV files inside the `DATA/` folder.

### 5. Run the pipeline

```bash
python src/main.py
```

---

## Pipeline Overview

The script runs the following steps in order:

- Data loading: train, test, oil prices, and holidays datasets
- Feature engineering: calendar features, lag features (1, 7, 14, 30 days), rolling statistics (mean, std), cyclic encoding (sin/cos), oil prices, holiday flags
- Preprocessing: one-hot encoding for store and product family
- Time series cross-validation: TimeSeriesSplit with 5 folds, evaluated on RMSE
- Best model selection: automatically picks the model with lowest average RMSE
- Submission: predictions saved to `outputs/submission/`

---

## Features Created

- Calendar: `year`, `month`, `day`, `dayofweek`, `weekofyear`, `dayofyear`
- Lag features: `lag_1`, `lag_7`, `lag_14`, `lag_30`
- Rolling statistics: `roll_mean_7/14/30`, `roll_std_7/14/30`
- Cyclic encoding: `month_sin`, `month_cos`, `dayofweek_sin`, `dayofweek_cos`
- External: `dcoilwtico` (oil price), `is_holiday`

---

## Contributing

1. Fork the project
2. Create your branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## Author

**AlejandroMoralesGomezDev**
- GitHub: [moralesgomez-dev](https://github.com/moralesgomez-dev)
- Kaggle: [moralesgomez](https://www.kaggle.com/moralesgomez)

---

## License

MIT License - see [LICENSE](LICENSE) for details.