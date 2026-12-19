# Large-Scale Flight Delay Prediction

A machine learning project that predicts whether a domestic flight in the United States is likely to experience a departure delay of 15 minutes or more.

## Project Overview

Flight delays can affect passengers, airlines, and airport operations. This project explores historical U.S. flight data and builds a binary classification model to estimate the likelihood that a flight will be delayed.

The dataset covers **2021–2025** and contains approximately **33.65 million flight records** before data preparation and modeling.

## Problem Definition

The task is a **Binary Classification** problem:

- **1 – Delayed:** Departure delay is 15 minutes or more.
- **0 – Not Delayed:** Departure delay is less than 15 minutes.

The goal is to predict the delay status using scheduled flight information.

## Dataset Overview

| Property | Description |
|---|---|
| Data Source | U.S. Bureau of Transportation Statistics (BTS) |
| Dataset Reference | MATH vs VIBES – EP 01 (Airports) |
| Coverage | 2021–2025 |
| Original Records | 33,653,101 |
| Number of Source Files | 5 |
| Number of Columns | 24 |
| File Format | Parquet |
| Data Type | U.S. Domestic Flight Data |

The original dataset files are not included in this repository because of their large size. They must be obtained separately to reproduce the full data analysis and preparation workflow.

## Machine Learning Model

The project uses a **Random Forest Classifier**.

The model was trained using data from **2021–2024** and evaluated on **2025** data.

### Model Features

- `year`
- `month`
- `day_of_month`
- `op_carrier`
- `origin`
- `dest`
- `arrival_hour`
- `crs_elapsed`
- `departure_hour`
- `is_weekend`

The trained model is stored in:

`models/flight_delay_model.joblib`

## Streamlit Application

The repository includes an interactive Streamlit application.

Users can enter scheduled flight details, including:

- Flight date
- Airline
- Origin airport
- Destination airport
- Departure hour
- Arrival hour
- Scheduled flight duration

The application displays:

- Predicted status: **Delayed** or **Not Delayed**.
- Estimated probability of a departure delay.

**Note:** This application provides a machine learning prediction based on the trained model. It does not retrieve live flight status information, and its prediction is not a guarantee of the actual flight outcome.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/shahdashry/Large-Scale-Flight-Delay-Prediction.git
cd Large-Scale-Flight-Delay-Prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
streamlit run app.py
```

**Important:** The trained model must be available at `models/flight_delay_model.joblib` for the application to run successfully.

## Technologies Used

- **Python** – Core programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical computing
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical data visualization
- **Scikit-learn** – Machine learning and model evaluation
- **Py
