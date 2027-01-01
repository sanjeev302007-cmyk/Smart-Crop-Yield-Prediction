# 🌱 Smart Crop Yield Prediction Using Deep Neural Networks

An intelligent machine learning and deep learning application that predicts agricultural crop yield using historical agricultural and environmental data.

## 📌 Project Overview

Smart Crop Yield Prediction uses machine learning and a Deep Neural Network (DNN) to estimate crop yield based on agricultural factors such as:

- Crop type
- Country / Area
- Year
- Average annual rainfall
- Average temperature
- Pesticide usage

The project aims to support data-driven agricultural planning through predictive analytics.

## 🎯 Objectives

- Predict crop yield using historical agricultural data.
- Analyze the relationship between environmental factors and crop production.
- Compare Linear Regression, Random Forest, and Deep Neural Network models.
- Evaluate model performance using standard regression metrics.
- Identify important features influencing crop yield.
- Develop a user-friendly Flask web application for predictions.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning |
| TensorFlow / Keras | Deep learning |
| Flask | Web application |
| HTML / CSS | Frontend development |
| Joblib | Model serialization |

## 📂 Project Structure

```text
Smart-Crop-Yield-Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── dnn_model.keras
│   ├── dnn_preprocessor.pkl
│   ├── linear_regression.pkl
│   └── random_forest.pkl
│
├── outputs/
│   ├── eda/
│   ├── dnn/
│   ├── baseline_metrics.csv
│   └── feature_importance.png
│
├── templates/
│   └── index.html
│
├── static/
│
├── app.py
├── train.py
├── clean_data.py
├── feature_engineering.py
├── eda.py
├── baseline_models.py
├── compare_models.py
├── dnn_model.py
├── feature_importance.py
├── requirements.txt
└── README.md
```

## 📊 Dataset

The project uses a historical crop yield dataset containing agricultural and environmental information.

**Dataset source:** [Crop Yield Prediction Dataset](https://github.com/ManikantaSanjay/crop_yield_prediction_regression)

The dataset includes crop type, area, year, rainfall, temperature, pesticide usage, and crop yield.

## ⚙️ Project Workflow

1. Dataset collection and inspection.
2. Data cleaning and preprocessing.
3. Feature engineering.
4. Exploratory Data Analysis (EDA).
5. Train-test splitting.
6. Linear Regression model development.
7. Random Forest model development.
8. Deep Neural Network development.
9. Model evaluation and comparison.
10. Feature importance analysis.
11. Flask web application development.

## 🤖 Machine Learning Models

Three regression models are implemented:

- **Linear Regression:** Baseline regression model.
- **Random Forest Regressor:** Ensemble learning model.
- **Deep Neural Network:** Neural network model for crop yield prediction.

## 📈 Evaluation Metrics

Model performance is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Mean Absolute Percentage Error (MAPE)

Actual evaluation values are available in the `outputs/` directory.

## 🌐 Web Application

The project includes a Flask-based web application that allows users to:

- Enter agricultural information.
- Select crop and area.
- Provide rainfall, temperature, pesticide usage, and year.
- Generate an estimated crop yield.
- View the prediction through a simple, minimalist interface.

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/sanjeev302007-cmyk/Smart-Crop-Yield-Prediction.git
```

### 2. Open the project folder

```bash
cd Smart-Crop-Yield-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask application

```bash
python app.py
```

### 7. Open in your browser

```text
http://127.0.0.1:5000
```

## 🔍 Feature Importance

Feature importance analysis is performed to understand which input variables contribute to crop yield predictions.

The generated feature importance results and visualization are available in the `outputs/` directory.

## 🔮 Future Enhancements

- Integrate real-time weather information.
- Include soil quality and fertilizer information.
- Incorporate genuine monthly weather time-series data for an LSTM model.
- Add batch CSV prediction.
- Generate downloadable prediction reports.
- Deploy the application online.

## 👩‍💻 Project Information

**Project Title:** Smart Crop Yield Prediction Using Deep Neural Networks

**Domain:** Agriculture, Environment & Renewable Energy

**Category:** Agricultural Forecasting

**Technologies:** Python, Machine Learning, Deep Learning, TensorFlow, Flask
## Trained Models

This project uses three machine learning models:

1. Linear Regression
2. Random Forest
3. Deep Neural Network (DNN)

### Download Random Forest Model

The trained Random Forest model is hosted in GitHub Releases.

[Download Random Forest Model](https://github.com/sanjeev302007-cmyk/Smart-Crop-Yield-Prediction/releases/tag/v1.0.0)

### Model Usage

The Random Forest model can be downloaded from the release page and loaded using Python.

```python
import pickle

with open("random_forest.pkl", "rb") as file:
    model = pickle.load(file)

print("Random Forest model loaded successfully!")
```

**Note:** Download the model before running code that uses it.

## 📄 License

This project is available for educational and learning purposes. Dataset ownership and redistribution remain subject to the original dataset's terms.
