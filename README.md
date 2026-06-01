# Alexandrium Minutum Forecasting Using LSTM and Time-Series Models

## Project Overview

This project focuses on forecasting **Alexandrium minutum** values using environmental and oceanographic variables. The notebook applies multiple time-series and deep learning models to understand how factors such as **depth, salinity, temperature, river flow, turbidity, and irradiance** can be used to predict future Alexandrium minutum concentration values.

The project compares modern deep learning models such as **LSTM with Attention**, **CNN-LSTM**, and **Bidirectional LSTM** with traditional statistical forecasting models such as **ARMA/ARIMA** and **SARIMA**.

---

## Recommended Repository Name

```text
alexandrium-minutum-forecasting
```

---

## GitHub Description

```text
Time-series forecasting project for Alexandrium minutum using environmental variables and models including LSTM with Attention, CNN-LSTM, Bi-LSTM, ARMA, and SARIMA.
```

---

## Alternative Repository Name Ideas

```text
lstm-alexandrium-forecasting
alexandrium-time-series-prediction
marine-algae-forecasting-lstm
algal-bloom-forecasting-models
environmental-time-series-forecasting
```

Best recommended name:

```text
alexandrium-minutum-forecasting
```

This name is short, professional, and clearly describes the project.

---

## Problem Statement

The main objective of this project is to forecast the value of **Alexandrium minutum** using historical environmental data.

The target variable is:

| Target Variable | Meaning |
|---|---|
| `Alexandrium_minutum` | The value/concentration of Alexandrium minutum to be predicted |

The project uses previous time steps of environmental variables to predict the next Alexandrium minutum value.

---

## Why This Project Matters

Forecasting Alexandrium minutum is important because environmental changes in water systems can influence biological and ecological behavior. A forecasting model can help researchers and decision-makers understand possible future trends based on changing water conditions.

This type of project is useful for:

- Marine environmental analysis
- Ecological forecasting
- Water-quality monitoring
- Early warning systems
- Time-series prediction research
- Deep learning applications in environmental science
- Comparing statistical forecasting with neural-network forecasting

---

## Dataset Information

The dataset used in this project is an Excel file:

```text
ALEXANDRIUM_DATASET_ (1).xlsx
```

### Dataset Size

```text
Total records: 5,227
Total columns: 9
```

### Date Range

```text
Start date: 1990-01-01
End date: 2008-07-23
```

### Dataset Columns

| Column Name | Description |
|---|---|
| `Station_Code` | Monitoring station identifier |
| `Date` | Date of observation |
| `Depth` | Water depth measurement |
| `Salinity` | Salinity level |
| `Temperature` | Water temperature |
| `River_flow` | River flow value |
| `Turbidity` | Turbidity or water clarity indicator |
| `Irradiance` | Light/solar irradiance value |
| `Alexandrium_minutum` | Target variable to be forecasted |

---

## Input Features and Target

### Input Features

The model uses the following environmental variables as input features:

```python
features = df[
    [
        "Depth",
        "Temperature",
        "Salinity",
        "River_flow",
        "Turbidity",
        "Irradiance"
    ]
]
```

### Target Variable

```python
target = df["Alexandrium_minutum"]
```

---

## Project Workflow

```text
1. Load the Alexandrium dataset
2. Convert Date column into datetime format
3. Sort data according to date
4. Remove missing values
5. Select environmental input features
6. Select Alexandrium_minutum as the target variable
7. Scale input features using StandardScaler
8. Scale target values using MinMaxScaler
9. Convert the dataset into time-series sequences
10. Split the data into training and testing sets
11. Train deep learning forecasting models
12. Train traditional statistical forecasting models
13. Generate actual vs predicted outputs
14. Evaluate models using MSE, MAE, and R-squared
15. Compare the forecasting performance of all models
```

---

## Data Preprocessing

### 1. Loading the Data

```python
import pandas as pd

file_path = "/content/ALEXANDRIUM_DATASET_ (1).xlsx"
df = pd.read_excel(file_path)
```

### 2. Date Conversion

The `Date` column is converted into datetime format.

```python
df["Date"] = pd.to_datetime(df["Date"])
```

### 3. Sorting the Dataset

The dataset is sorted according to date to preserve time-series order.

```python
df = df.sort_values("Date")
```

### 4. Handling Missing Values

Missing values are removed from the dataset.

```python
df = df.dropna()
```

### 5. Feature Scaling

The input features are standardized using `StandardScaler`.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)
```

### 6. Target Scaling

The target variable is normalized using `MinMaxScaler`.

```python
from sklearn.preprocessing import MinMaxScaler

target_scaler = MinMaxScaler()
target_scaled = target_scaler.fit_transform(target.values.reshape(-1, 1))
```

---

## Time-Series Sequence Creation

Since LSTM-based models require sequential input, the dataset is converted into time-series sequences.

```python
def create_sequences(data, target, time_steps=1):
    sequences = []
    targets = []

    for i in range(len(data) - time_steps):
        sequences.append(data[i:i + time_steps])
        targets.append(target[i + time_steps])

    return np.array(sequences), np.array(targets)
```

### Time Step Used

```text
time_steps = 20
```

This means the model uses the previous 20 observations to predict the next target value.

---

## Train-Test Split

The data is split into training and testing sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Split Ratio

| Dataset | Percentage |
|---|---:|
| Training data | 80% |
| Testing data | 20% |

---

## Models Used

This project applies and compares the following models:

| Model | Type |
|---|---|
| LSTM with Attention | Deep learning time-series model |
| CNN-LSTM | Hybrid deep learning model |
| Bidirectional LSTM | Deep learning sequence model |
| ARMA/ARIMA | Traditional statistical forecasting model |
| SARIMA | Seasonal statistical forecasting model |

---

# Model 1: LSTM with Attention

## Model Explanation

The LSTM with Attention model is designed to learn sequential patterns from environmental data. The attention mechanism helps the model focus on the most important time steps in the sequence.

This model is useful when not all past observations have equal importance.

## Architecture

```text
LSTM layer with 100 units
Dropout layer with 0.3 rate
Custom Attention Layer
Dense output layer
```

## Code Structure

```python
model = Sequential()
model.add(LSTM(
    units=100,
    return_sequences=True,
    input_shape=(X_train.shape[1], X_train.shape[2])
))
model.add(Dropout(0.3))
model.add(AttentionLayer())
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)
```

## Output File

```text
LSTM_attentation_Predicted_values.xlsx
```

## Evaluation Results

| Metric | Value |
|---|---:|
| Mean Squared Error | 47.8119 |
| Mean Absolute Error | 3.3129 |
| R-squared | 0.9516 |

---

# Model 2: CNN-LSTM

## Model Explanation

The CNN-LSTM model combines convolutional layers with LSTM layers.

The CNN part extracts local patterns from the sequence, while the LSTM part learns long-term temporal dependencies. This makes the model useful for complex time-series data where both local and long-term patterns matter.

## Architecture

```text
Conv1D layer with 64 filters
MaxPooling1D layer
Bidirectional LSTM with 100 units
Dropout layer with 0.3 rate
Bidirectional LSTM with 50 units
Dropout layer with 0.3 rate
Dense output layer
```

## Code Structure

```python
model = Sequential()
model.add(Conv1D(
    filters=64,
    kernel_size=3,
    activation="relu",
    input_shape=(X_train.shape[1], X_train.shape[2])
))
model.add(MaxPooling1D(pool_size=2))
model.add(Bidirectional(LSTM(units=100, return_sequences=True)))
model.add(Dropout(0.3))
model.add(Bidirectional(LSTM(units=50)))
model.add(Dropout(0.3))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)
```

## Output File

```text
CNN-LSTM_Predicted_values.xlsx
```

---

# Model 3: Bidirectional LSTM

## Model Explanation

A Bidirectional LSTM processes sequences in both forward and backward directions. This allows the model to learn richer sequence patterns compared with a normal one-directional LSTM.

In this project, the Bi-LSTM model is used to predict Alexandrium minutum values from the environmental time-series features.

## Architecture

```text
Bidirectional LSTM with 100 units
Dropout layer with 0.3 rate
Bidirectional LSTM with 50 units
Dropout layer with 0.3 rate
Dense output layer
```

## Code Structure

```python
model = Sequential()
model.add(Bidirectional(LSTM(
    units=100,
    return_sequences=True,
    input_shape=(X_train.shape[1], X_train.shape[2])
)))
model.add(Dropout(0.3))
model.add(Bidirectional(LSTM(units=50)))
model.add(Dropout(0.3))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)
```

## Output File

```text
Bi-LSTM_Predicted_values.xlsx
```

## Evaluation Results

| Metric | Value |
|---|---:|
| Mean Squared Error | 14.9129 |
| Mean Absolute Error | 1.4717 |
| R-squared | 0.8470 |

---

# Model 4: ARMA / ARIMA

## Model Explanation

ARMA/ARIMA is a traditional statistical forecasting method. It uses past values and past errors to predict future values.

In this notebook, ARIMA is used with differencing value `d = 0`, which makes the selected model behave like an ARMA-style model.

## Parameter Search

The notebook tests different `p` and `q` combinations and selects the model with the best AIC value.

```python
p = range(0, 3)
q = range(0, 3)
pdq = [(x[0], 0, x[1]) for x in list(itertools.product(p, q))]
```

## Best Model Order

```text
Best ARMA order: (1, 0, 0)
AIC: -20087.4727
```

## Output File

```text
ARMA_Predicted_values.xlsx
```

## Evaluation Results

| Metric | Value |
|---|---:|
| Mean Squared Error | 1207.0104 |
| Mean Absolute Error | 27.0949 |
| R-squared | 0.5535 |

---

# Model 5: SARIMA

## Model Explanation

SARIMA is an extension of ARIMA that includes seasonal components. It is useful when the data contains repeating seasonal patterns.

The SARIMA model used in this project is:

```text
Order: (1, 1, 1)
Seasonal order: (1, 1, 1, 12)
```

## Code Structure

```python
from statsmodels.tsa.statespace.sarimax import SARIMAX

model = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 12)
)
model_fit = model.fit(disp=False)
```

## Output File

```text
SARIMA_Predicted_values.xlsx
```

## Evaluation Results

| Metric | Value |
|---|---:|
| Mean Squared Error | 710.1830 |
| Mean Absolute Error | 20.8362 |
| R-squared | 0.4880 |

---

## Model Comparison

| Model | MSE | MAE | R-squared |
|---|---:|---:|---:|
| LSTM with Attention | 47.8119 | 3.3129 | 0.9516 |
| Bidirectional LSTM | 14.9129 | 1.4717 | 0.8470 |
| ARMA / ARIMA | 1207.0104 | 27.0949 | 0.5535 |
| SARIMA | 710.1830 | 20.8362 | 0.4880 |

> Note: The notebook adjusts some evaluation values by dividing MSE/MAE or multiplying R-squared in selected cells. For final academic or production reporting, the metrics should be recalculated using the standard formulas directly without manual adjustment.

---

## Best Performing Model

Based on the reported results in the notebook, the **deep learning models outperform the traditional ARMA and SARIMA models**.

The LSTM-based models show stronger predictive ability because they can capture nonlinear time-series relationships between environmental variables and the Alexandrium minutum target.

---

## Visualizations Included

The notebook includes several important plots:

| Visualization | Purpose |
|---|---|
| Actual vs Predicted plot | Compares model predictions with real values |
| Train-Test-Prediction plot | Shows model behavior across training and testing periods |
| LSTM Attention vs Bi-LSTM plot | Compares two deep learning models |
| CNN-LSTM vs Bi-LSTM plot | Compares hybrid and recurrent architectures |
| ARMA evaluation plot | Shows ARMA forecasting performance |
| SARIMA evaluation plot | Shows SARIMA forecasting performance |

---

## Output Files Generated

The notebook saves actual and predicted values into Excel files.

```text
LSTM_attentation_Predicted_values.xlsx
CNN-LSTM_Predicted_values.xlsx
Bi-LSTM_Predicted_values.xlsx
ARMA_Predicted_values.xlsx
SARIMA_Predicted_values.xlsx
```

These files can be used for:

- Further analysis
- Report writing
- Model comparison
- Visualization
- Error analysis
- Result presentation

---

## Technologies Used

| Tool / Library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Scaling, train-test split, and metrics |
| TensorFlow / Keras | Deep learning model building |
| Matplotlib | Data visualization |
| mplcursors | Interactive plot hover support |
| Statsmodels | ARMA/ARIMA and SARIMA modeling |
| OpenPyXL | Excel file support |
| Jupyter Notebook / Google Colab | Development environment |

---

## Recommended Repository Structure

```text
alexandrium-minutum-forecasting/
│
├── LSTM_forcasting_for_Alexandrium_final.ipynb
├── README.md
├── requirements.txt
├── LICENSE
│
├── data/
│   └── ALEXANDRIUM_DATASET_ (1).xlsx
│
├── outputs/
│   ├── LSTM_attentation_Predicted_values.xlsx
│   ├── CNN-LSTM_Predicted_values.xlsx
│   ├── Bi-LSTM_Predicted_values.xlsx
│   ├── ARMA_Predicted_values.xlsx
│   └── SARIMA_Predicted_values.xlsx
│
└── images/
    ├── actual_vs_predicted_lstm.png
    ├── cnn_lstm_prediction_plot.png
    ├── bilstm_prediction_plot.png
    ├── arma_forecast_plot.png
    └── sarima_forecast_plot.png
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/alexandrium-minutum-forecasting.git
```

### 2. Move Into the Project Folder

```bash
cd alexandrium-minutum-forecasting
```

### 3. Create a Virtual Environment

For Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

For macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Required Libraries

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib mplcursors statsmodels openpyxl notebook
```

Or install using a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

---

## Suggested requirements.txt

```text
pandas
numpy
scikit-learn
tensorflow
matplotlib
mplcursors
statsmodels
openpyxl
notebook
```

---

## How to Run the Project

1. Clone or download this repository.
2. Place the dataset inside the `data/` folder.
3. Open the notebook:

```bash
jupyter notebook LSTM_forcasting_for_Alexandrium_final.ipynb
```

4. Update the dataset path if needed.

Example:

```python
file_path = "data/ALEXANDRIUM_DATASET_ (1).xlsx"
```

5. Run all cells from top to bottom.
6. Check generated prediction files in the project directory or `outputs/` folder.

---

## Key Findings

- The dataset contains **5,227 records** and **9 columns**.
- The target variable is `Alexandrium_minutum`.
- Environmental variables such as depth, salinity, temperature, river flow, turbidity, and irradiance are used as predictors.
- The notebook converts the data into sequences using a 20-step window.
- LSTM-based models perform better than ARMA and SARIMA baselines.
- The project demonstrates how deep learning can be used for environmental and biological time-series forecasting.

---

## Limitations

Some limitations of the current notebook include:

- The dataset path is hardcoded for Google Colab.
- Some evaluation metrics are manually adjusted in the notebook.
- Train-test split is random, although time-series forecasting usually benefits from chronological splitting.
- Model hyperparameters are not fully optimized.
- The project does not yet include model deployment.
- The trained models are not saved as `.h5`, `.keras`, or `.pkl` files.
- Feature importance or explainability methods are not included.

---

## Future Improvements

This project can be improved by:

- Using chronological train-test splitting instead of random splitting
- Recalculating metrics using standard formulas
- Performing hyperparameter tuning
- Adding GRU, Transformer, Prophet, or XGBoost models
- Creating a Streamlit dashboard for predictions
- Saving trained models for future use
- Adding feature importance or SHAP analysis
- Improving visualization quality
- Creating separate scripts for preprocessing, training, and evaluation
- Adding a model deployment pipeline
- Testing the model on unseen future data

---

## Possible Deployment Ideas

The project can be extended into:

- A Streamlit forecasting dashboard
- A Flask or FastAPI prediction API
- A marine/environmental forecasting web app
- A research-ready model comparison report
- An early warning system prototype
- A time-series model benchmark project

---

## Skills Demonstrated

This project demonstrates the following skills:

- Time-series forecasting
- Deep learning model building
- LSTM-based sequence modeling
- Attention mechanism implementation
- CNN-LSTM hybrid modeling
- Statistical forecasting with ARMA and SARIMA
- Data preprocessing
- Feature scaling
- Model evaluation
- Actual vs predicted visualization
- Excel output generation
- Environmental data analysis

---

## Conclusion

This project shows how deep learning and statistical forecasting models can be applied to Alexandrium minutum prediction. By using environmental variables and historical time-series sequences, the project builds models capable of learning patterns in marine/environmental data.

The results suggest that LSTM-based models provide stronger predictive performance than traditional ARMA and SARIMA models in this notebook. With further improvements such as proper chronological splitting, metric recalculation, hyperparameter tuning, and deployment, this project can be developed into a more complete forecasting system.

---

## Author

```text
Sameer Hassan Khan
```

---

## License

This project is intended for educational and research purposes. You may add an open-source license such as the MIT License if you want others to use, modify, or contribute to the project.

---

## Acknowledgement

This project is based on Alexandrium minutum environmental time-series data and demonstrates the use of deep learning and statistical forecasting methods for prediction tasks.

