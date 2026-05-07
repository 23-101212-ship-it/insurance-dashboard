import streamlit as st 
import pandas as pd 
import seaborn as sns 
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.metrics import confusion_matrix 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression, Ridge 
from sklearn.tree import DecisionTreeClassifier 

# ------------------------- 
# LOAD DATA 
# ------------------------- 
df = pd.read_csv("insurance.csv")
 
st.title("Insurance Data Dashboard")

# -------------------------
# PREPROCESSING + MODELS (RUN ONCE)
# -------------------------
X = pd.get_dummies(df[["age", "bmi", "children", "smoker"]], drop_first=True)

y_reg = df["charges"]
y_clf = (df["charges"] > 20000).astype(int)

X_train, X_test, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

_, _, y_clf_train, y_clf_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

lin_model = LinearRegression()
lin_model.fit(X_train, y_reg_train)

ridge_model = Ridge()
ridge_model.fit(X_train, y_reg_train)

clf_model = DecisionTreeClassifier()
clf_model.fit(X_train, y_clf_train)

# -------------------------
# SIDEBAR FILTERS
# -------------------------
st.sidebar.header("Filters")

smoker_filter = st.sidebar.selectbox("Smoker", df["smoker"].unique())

min_age, max_age = int(df["age"].min()), int(df["age"].max())
age_range = st.sidebar.slider("Age range", min_age, max_age, (18, 60))

region_filter = st.sidebar.multiselect(
    "Region",
    df["region"].unique(),
    df["region"].unique()
)

# -------------------------
# PREDICTION INPUT
# -------------------------
st.sidebar.header("Prediction Input")

age = st.sidebar.number_input("Age", 18, 100, 30)
bmi = st.sidebar.number_input("BMI", 10.0, 50.0, 25.0)
children = st.sidebar.number_input("Children", 0, 10, 0)
smoker_input = st.sidebar.selectbox("Smoker (Input)", ["yes", "no"])

input_df = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "children": [children],
    "smoker_yes": [1 if smoker_input == "yes" else 0]
})

input_df = input_df.reindex(columns=X.columns, fill_value=0)

# -------------------------
# FILTER DATA
# -------------------------
filtered_df = df[
    (df["smoker"] == smoker_filter) &
    (df["age"] >= age_range[0]) &
    (df["age"] <= age_range[1]) &
    (df["region"].isin(region_filter))
]

# -------------------------
# PREDICTIONS
# -------------------------
lin_pred = lin_model.predict(input_df)[0]
risk_pred = clf_model.predict(input_df)[0]

st.sidebar.subheader("Predictions")

st.sidebar.write("💰 Predicted Charges:", round(lin_pred, 2))

if risk_pred == 1:
    st.sidebar.error("⚠ High Risk")
else:
    st.sidebar.success("Low Risk")



# =========================
# TAB STRUCTURE
# =========================
tab1, tab2, tab3 = st.tabs(["Data", "Predictions", "Evaluation"])

# -------------------------
# TAB 1 - DATA
# -------------------------
with tab1:
    st.subheader("Filtered Dataset Preview")

    num_rows = st.slider("Rows to display", 5, len(filtered_df), 20)
    st.dataframe(filtered_df.head(num_rows))

    st.subheader("Age vs Charges")
    fig1, ax1 = plt.subplots()
    sns.scatterplot(x="age", y="charges", data=filtered_df, ax=ax1)
    st.pyplot(fig1)

    st.subheader("Smoking Impact on Charges")
    fig2, ax2 = plt.subplots()
    sns.boxplot(x="smoker", y="charges", data=filtered_df, ax=ax2)
    st.pyplot(fig2)

    st.subheader("Correlation Matrix")
    fig3, ax3 = plt.subplots()
    corr = filtered_df.select_dtypes(include=np.number).corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax3)
    st.pyplot(fig3)

# -------------------------
# TAB 2 - PREDICTIONS (IMPORTANT FIX)
# -------------------------
with tab2:
    st.subheader("Live Model Predictions")

    st.write("### Input Values")
    st.write("Age:", age)
    st.write("BMI:", bmi)
    st.write("Children:", children)
    st.write("Smoker:", smoker_input)

    st.write("---")

    st.subheader("Model Outputs")

    st.write("💰 Predicted Insurance Charges:")
    st.success(round(lin_pred, 2))

    if risk_pred == 1:
        st.error("⚠ High Risk Patient")
    else:
        st.success("Low Risk Patient")

    st.info("Prediction is based on Linear Regression (charges) + Decision Tree (risk classification)")

# -------------------------
# TAB 3 - EVALUATION
# -------------------------
with tab3:
    st.subheader("Regression Model Evaluation")

    y_pred = lin_model.predict(X_test)

    fig4, ax4 = plt.subplots()
    ax4.scatter(y_reg_test, y_pred)
    ax4.set_xlabel("Actual Charges")
    ax4.set_ylabel("Predicted Charges")
    ax4.set_title("Actual vs Predicted (Linear Regression)")
    st.pyplot(fig4)

    st.subheader("Classification Model Evaluation")

    y_pred_class = clf_model.predict(X_test)

    cm = confusion_matrix(y_clf_test, y_pred_class)

    fig5, ax5 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax5)

    ax5.set_xlabel("Predicted")
    ax5.set_ylabel("Actual")
    ax5.set_title("Confusion Matrix")

    st.pyplot(fig5)