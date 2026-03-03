# 🚗 Car Insurance Claim Prediction

A complete Machine Learning pipeline designed to predict whether a policyholder will file an insurance claim. The primary technical challenge addressed in this project is the severe class imbalance in the dataset.

## ✨ Key Features & Techniques

* **Advanced Feature Engineering:** Built custom Regex parsers to extract numerical values from raw text strings (e.g., converting `"60Nm@3500rpm"` into separate `Torque` and `RPM` numeric features).
* **Imbalanced Data Handling:** Implemented a hybrid resampling pipeline using `imbalanced-learn`. Combined **SMOTE** (Synthetic Minority Over-sampling) with **RandomUnderSampler** to create a perfectly balanced training environment.
* **Model Optimization:** Trained a `RandomForestClassifier` with hyperparameter tuning via cross-validation and custom class weights.
* **Comprehensive Evaluation:** Bypassed misleading accuracy metrics by focusing on the Precision-Recall Curve, F1-Score, and ROC-AUC for the minority class.

## 📁 Project Structure

* `data_balancing.py` - Script that applies SMOTE and generates the balanced dataset.
* `model_training.py` - The main pipeline: preprocessing, encoding, model training, and visualization.

## 🚀 Technologies Used

* **Python 3**
* **Pandas & NumPy** (Data manipulation)
* **Scikit-Learn** (Modeling, cross-validation, metrics)
* **Imbalanced-Learn** (SMOTE pipeline)
* **Matplotlib & Seaborn** (Data visualization & ROC/PR curves)

## 📊 Visualizations Included

The script automatically generates several business-ready reports:
1. Feature Importance Chart (Top 15 predictors)
2. Confusion Matrix
3. ROC Curve & AUC Score
4. Precision-Recall Curve

## 📝 License
This project is open-source and available under the MIT License.
