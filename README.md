# Medical Insurance Cost & Risk Analysis 🏥

## 👥 Group Members
* **Malak Ramy:** PowerPoint, Dataset, Regression Models  
* **Jana Wael:** Dashboard, Report, Model Expansion  
* **Mariam Mahmoud:** Report, Dataset, Regression Models, Project Video  
* **Clara Tawab:** Data Visualization, Classification Models  
* **Omar Nasr:** Classification Models  

---

## 📋 Project Overview
This project analyzes a dataset of **1,338 individuals** to identify the primary drivers of medical insurance costs. We utilized a combination of exploratory data analysis (EDA) and machine learning to predict insurance charges and classify patients into risk categories.

**Key Research Question:** How do lifestyle choices (smoking, BMI) and demographics (age, region) impact healthcare expenses, and can we accurately predict high-risk patients?

---

## 🚀 Key Findings
* **Primary Cost Driver:** Smoking status has a dominant correlation of **0.83** with insurance charges.
* **Age & BMI:** Age shows a moderate correlation of **0.34**, while BMI shows a lower correlation of **0.19**, indicating that smoking is the most aggressive price driver in this dataset.
* **Risk Threshold:** We successfully identified "High-Risk" patients—those with charges exceeding **$20,000**—with up to **95% accuracy**.

---

## 🛠️ Model Suite (Model Expansion Bonus)
We implemented an expanded suite of **7 different models** to ensure the most robust predictions possible:

### **Regression (Predicting Exact Costs)**
1. **Linear Regression:** Our top performer ($R^2 \approx 0.80$).
2. **Ridge Regression:** Used to prevent overfitting via regularization.
3. **Random Forest Regressor:** Used to capture non-linear interactions.

### **Classification (Identifying Risk >$20k)**
4. **Logistic Regression:** Baseline risk classification.
5. **Decision Tree:** High interpretability for cost-splitting logic.
6. **Random Forest Classifier:** Improved accuracy through ensemble learning.
7. **K-Nearest Neighbors (KNN):** Feature-proximity based classification.

---

