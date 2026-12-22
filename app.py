
import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
# --------------------------------
# 1. Load Model and Feature Names
# --------------------------------

model = joblib.load("customer_churn_model.pkl")

with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)


# --------------------------------
# 2. Streamlit Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# Professional UI Styling
# --------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #f4f7ff, #eef1ff);
}

/* Main title */
h1 {
    color: #172554;
    font-weight: 800;
}

/* Section headings */
h2, h3 {
    color: #263b75;
    font-weight: 700;
}


/* Premium Dashboard Metric Cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #ffffff, #eef2ff);
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #dbe4ff;
    border-top: 4px solid #6366f1;
    box-shadow: 0 6px 18px rgba(49, 46, 129, 0.10);
    transition: transform 0.2s ease;
}

[data-testid="stMetricLabel"] {
    color: #475569;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #312e81;
    font-size: 30px;
    font-weight: 800;
}


/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #4338ca, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}

/* Button hover */
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #312e81;
    color: white;
    border: none;
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 9px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #dbe4ff;
    border-radius: 12px;
    overflow: hidden;
}

/* Dividers */
hr {
    border-color: #cbd5e1;
}

</style>
""", unsafe_allow_html=True)


# Initialize session states

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = None


# --------------------------------
# 3. Application Title
# --------------------------------


st.markdown("""
<div style="
    background: linear-gradient(110deg, #172554, #4338ca, #7c3aed);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 20px;
    box-shadow: 0 6px 18px rgba(30, 41, 100, 0.18);
">
    <h1 style="color:white; margin:0; font-size:32px;">
        📊 AI-Based Customer Churn Prediction
    </h1>
    <p style="color:#e0e7ff; font-size:16px; margin-top:10px;">
        Intelligent Customer Analytics | Churn Prediction |
        Retention Recommendations
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()



# --------------------------------
# 4. Customer Details Form
# --------------------------------

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    # Personal Information
    with col1:

        st.markdown("### Personal Information")

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner",
            ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["No", "Yes"]
        )

        st.markdown("### Phone Services")

        phone = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        if phone == "No":
            multiple_lines = "No phone service"
            st.info("Multiple Lines: No phone service")
        else:
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes"]
            )

        st.markdown("### Internet Services")

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    # Additional Services
    with col2:

        st.markdown("### Additional Services")

        if internet == "No":

            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

            st.info(
                "Internet-based services: No internet service"
            )

        else:

            service_options = ["No", "Yes"]

            online_security = st.selectbox(
                "Online Security",
                service_options
            )

            online_backup = st.selectbox(
                "Online Backup",
                service_options
            )

            device_protection = st.selectbox(
                "Device Protection",
                service_options
            )

            tech_support = st.selectbox(
                "Tech Support",
                service_options
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                service_options
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                service_options
            )

        st.markdown("### Contract and Payment")

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    # Account Information
    st.markdown("### Account Information")

    col3, col4, col5 = st.columns(3)

    with col3:
        tenure = st.slider(
            "Tenure (Months)",
            0,
            72,
            12
        )

    with col4:
        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

    with col5:
        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# --------------------------------
# 5. Single Customer Prediction
# --------------------------------

if submitted:

    input_data = {
        col: 0 for col in feature_columns
    }

    # Numeric Features
    input_data["SeniorCitizen"] = int(senior == "Yes")
    input_data["tenure"] = tenure
    input_data["MonthlyCharges"] = monthly_charges
    input_data["TotalCharges"] = total_charges

    # Categorical Feature Function
    def set_category(prefix, value):

        column_name = f"{prefix}_{value}"

        if column_name in input_data:
            input_data[column_name] = 1

    # Set Categorical Values
    set_category("gender", gender)
    set_category("Partner", partner)
    set_category("Dependents", dependents)
    set_category("PhoneService", phone)
    set_category("MultipleLines", multiple_lines)
    set_category("InternetService", internet)
    set_category("OnlineSecurity", online_security)
    set_category("OnlineBackup", online_backup)
    set_category("DeviceProtection", device_protection)
    set_category("TechSupport", tech_support)
    set_category("StreamingTV", streaming_tv)
    set_category("StreamingMovies", streaming_movies)
    set_category("Contract", contract)
    set_category("PaperlessBilling", paperless)
    set_category("PaymentMethod", payment)

    # Create Input DataFrame
    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    # Predict Probability
    probability = model.predict_proba(input_df)[0][1]

    # Apply Threshold
    prediction = int(probability >= 0.50)

    # --------------------------------
    # 6. Retention Recommendations
    # --------------------------------

    if prediction == 1 and probability >= 0.75:

        recommendation = (
            "High Risk: Offer special discounts "
            "and personalized customer support."
        )

    elif prediction == 1:

        recommendation = (
            "Medium Risk: Contact customer "
            "and suggest suitable plans."
        )

    else:

        recommendation = (
            "Low Risk: Continue good service "
            "and provide loyalty benefits."
        )

    # Save Prediction History
    customer_number = (
        len(st.session_state.prediction_history) + 1
    )

    st.session_state.prediction_history.append({
        "Customer": f"Customer {customer_number}",
        "Churn Probability": round(probability * 100, 2),
        "Prediction": "Churn" if prediction == 1 else "Stay",
        "Retention Recommendation": recommendation
    })

    # --------------------------------
    # 7. Display Prediction Results
    # --------------------------------

    
    # --------------------------------
    # 7. Display Prediction Results
    # --------------------------------

    st.divider()

    st.markdown("""
    <div style="
        background: white;
        padding: 18px 22px;
        border-left: 6px solid #7c3aed;
        border-radius: 12px;
        margin: 20px 0;
        box-shadow: 0 3px 12px rgba(30, 41, 100, 0.07);
    ">
        <h2 style="color:#263b75; margin:0;">
            🎯 Prediction Results
        </h2>
        <p style="color:#64748b; margin:6px 0 0 0;">
            AI-powered customer churn risk assessment.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1 and probability >= 0.75:

        st.error("⚠️ High Risk: Customer is likely to Churn")

        st.markdown("### High-Risk Retention Recommendations")

        st.write("- Offer special discounts.")
        st.write("- Provide personalized customer support.")
        st.write("- Suggest suitable long-term contracts.")
        st.write("- Contact the customer immediately.")

    elif prediction == 1:

        st.warning("⚠️ Medium Risk: Customer may Churn")

        st.markdown("### Medium-Risk Retention Recommendations")

        st.write("- Contact the customer.")
        st.write("- Suggest suitable service plans.")
        st.write("- Review customer complaints.")
        st.write("- Offer loyalty benefits.")

    else:

        st.success("✅ Low Risk: Customer is likely to Stay")

        st.markdown("### Customer Retention Suggestions")

        st.write("- Continue good customer service.")
        st.write("- Maintain regular engagement.")
        st.write("- Provide loyalty benefits when appropriate.")

    st.caption(
        "Predictions are model estimates, "
        "not guarantees of customer behavior."
    )

# --------------------------------
# 8. Batch Customer Churn Prediction
# --------------------------------

st.divider()

st.title("📂 Batch Customer Churn Prediction")

st.write(
    "Predict churn for multiple customers "
    "using a CSV dataset."
)

csv_path = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

try:

    batch_df = pd.read_csv(csv_path)

    st.subheader("Customer Dataset")

    st.write("Total Records:", len(batch_df))

    st.dataframe(
        batch_df.head(),
        use_container_width=True
    )

    required_columns = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in batch_df.columns
    ]

    if missing_columns:

        st.error(
            f"Missing columns: {missing_columns}"
        )

    else:

        if st.button("Predict All Customers"):

            # Customer IDs
            if "customerID" in batch_df.columns:

                customer_ids = (
                    batch_df["customerID"].astype(str)
                )

            else:

                customer_ids = pd.Series(
                    [
                        f"Customer {i+1}"
                        for i in range(len(batch_df))
                    ]
                )

            # Prepare Features
            batch_features = batch_df.drop(
                columns=["customerID", "Churn"],
                errors="ignore"
            ).copy()

            # Convert TotalCharges
            batch_features["TotalCharges"] = pd.to_numeric(
                batch_features["TotalCharges"],
                errors="coerce"
            )

            batch_features = batch_features.fillna(0)

            # One-Hot Encoding
            batch_features = pd.get_dummies(
                batch_features,
                drop_first=True,
                dtype=int
            )

            # Match Model Features
            batch_features = batch_features.reindex(
                columns=feature_columns,
                fill_value=0
            )

            # Generate Predictions
            probabilities = model.predict_proba(
                batch_features
            )[:, 1]

            predictions = (
                probabilities >= 0.50
            ).astype(int)

            # Generate Recommendations
            recommendations = []

            for prob, pred in zip(
                probabilities,
                predictions
            ):

                if pred == 1 and prob >= 0.75:

                    recommendations.append(
                        "High Risk: Offer special discounts, "
                        "personalized support and long-term contracts."
                    )

                elif pred == 1:

                    recommendations.append(
                        "Medium Risk: Contact customer, "
                        "understand concerns and offer suitable plans."
                    )

                else:

                    recommendations.append(
                        "Low Risk: Continue good service, "
                        "regular engagement and loyalty benefits."
                    )

            # Create Results DataFrame
            results_df = pd.DataFrame({
                "Customer": customer_ids,
                "Churn Probability": (
                    probabilities * 100
                ).round(2),
                "Prediction": [
                    "Churn" if p == 1 else "Stay"
                    for p in predictions
                ],
                "Retention Recommendation": recommendations
            })

            st.session_state.batch_results = results_df

        # --------------------------------
        # Display Batch Results
        # --------------------------------

        if st.session_state.batch_results is not None:

            results_df = st.session_state.batch_results

            st.subheader("Batch Prediction Results")

            total_customers = len(results_df)

            churn_customers = (
                results_df["Prediction"] == "Churn"
            ).sum()

            stay_customers = (
                results_df["Prediction"] == "Stay"
            ).sum()

            churn_rate = (
                churn_customers / total_customers
            ) * 100 if total_customers > 0 else 0

            # Dashboard Metrics
            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Customers",
                total_customers
            )

            col2.metric(
                "Likely to Churn",
                int(churn_customers)
            )

            col3.metric(
                "Likely to Stay",
                int(stay_customers)
            )

            col4.metric(
                "Churn Rate",
                f"{churn_rate:.2f}%"
            )

            # Batch Churn Chart
            st.subheader("Batch Churn Analysis")

            chart_data = pd.DataFrame({
                "Customer Status": ["Churn", "Stay"],
                "Count": [
                    int(churn_customers),
                    int(stay_customers)
                ]
            })

            fig, ax = plt.subplots()

            ax.bar(
                chart_data["Customer Status"],
                chart_data["Count"]
            )

            ax.set_title("Batch Churn vs Stay")
            ax.set_xlabel("Customer Status")
            ax.set_ylabel("Number of Customers")
            ax.set_ylim(bottom=0)

            st.pyplot(fig)
            plt.close(fig)

            # Results Table
            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            # Download Batch Predictions
            csv_output = results_df.to_csv(index=False)

            st.download_button(
                label="Download Batch Predictions",
                data=csv_output,
                file_name="batch_churn_predictions.csv",
                mime="text/csv"
            )

except FileNotFoundError:

    st.error(
        "Customer dataset not found. "
        "Please check the CSV file in your project folder."
    )


# --------------------------------
# 9. Customer Analytics Dashboard
# --------------------------------

st.divider()


st.markdown("""
<div style="
    background: white;
    padding: 18px 22px;
    border-left: 6px solid #6366f1;
    border-radius: 12px;
    margin: 20px 0;
    box-shadow: 0 3px 12px rgba(30, 41, 100, 0.07);
">
    <h2 style="color:#263b75; margin:0;">
        📈 Customer Analytics Dashboard
    </h2>
    <p style="color:#64748b; margin:6px 0 0 0;">
        Monitor customer predictions and churn trends.
    </p>
</div>
""", unsafe_allow_html=True)


# Combine Single and Batch Predictions
history = st.session_state.prediction_history.copy()

if st.session_state.batch_results is not None:

    combined_history = pd.concat(
        [
            pd.DataFrame(history),
            st.session_state.batch_results
        ],
        ignore_index=True
    )

else:

    combined_history = pd.DataFrame(history)

if not combined_history.empty:

    total = len(combined_history)

    churn_count = (
        combined_history["Prediction"] == "Churn"
    ).sum()

    stay_count = (
        combined_history["Prediction"] == "Stay"
    ).sum()

    churn_rate = (
        churn_count / total
    ) * 100 if total > 0 else 0

    # Dashboard Metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        total
    )

    col2.metric(
        "Likely to Churn",
        int(churn_count)
    )

    col3.metric(
        "Likely to Stay",
        int(stay_count)
    )

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    # Churn vs Stay Chart
    st.subheader("Churn vs Stay Analysis")

    chart_data = pd.DataFrame({
        "Customer Status": ["Churn", "Stay"],
        "Count": [
            int(churn_count),
            int(stay_count)
        ]
    })

   
    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        chart_data["Customer Status"],
        chart_data["Count"],
        color=["#ef4444", "#6366f1"],
        width=0.5
    )

    ax.set_title(
        "Customer Churn vs Stay",
        fontsize=16,
        fontweight="bold",
        color="#263b75",
        pad=18
    )

    ax.set_xlabel("Customer Status")
    ax.set_ylabel("Number of Customers")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontweight="bold"
        )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

        # --------------------------------
    # Model Performance Analysis
    # --------------------------------

    st.divider()

    st.subheader("🤖 Model Performance Analysis")

    st.write(
        "Performance of the Logistic Regression model "
        "on the held-out test dataset."
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", "74.02%")
    col2.metric("Precision", "51%")
    col3.metric("Recall", "79%")
    col4.metric("F1-Score", "0.62")
    col5.metric("ROC-AUC", "0.841")
        # Confusion Matrix

    st.subheader("Confusion Matrix")

    confusion_matrix = [
        [749, 286],
        [80, 294]
    ]

    fig, ax = plt.subplots()

    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stay", "Churn"],
        yticklabels=["Stay", "Churn"],
        ax=ax
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title("Logistic Regression Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "These metrics represent model evaluation results "
        "on the test dataset, not live prediction performance."
    )
        # --------------------------------
    # Feature Importance Analysis
    # --------------------------------

    st.divider()

    st.subheader("📊 Feature Importance Analysis")

    # Get Logistic Regression model
    if hasattr(model, "named_steps"):
        final_model = list(model.named_steps.values())[-1]
    else:
        final_model = model

    if hasattr(final_model, "coef_"):

        coefficients = final_model.coef_[0]

        if len(coefficients) == len(feature_columns):

            importance_df = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": abs(coefficients)
            })

            # Select Top 10 Features
            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=False
            ).head(10)

            st.write(
                "Top 10 features based on absolute "
                "Logistic Regression coefficients."
            )

            # Feature Importance Chart
            fig, ax = plt.subplots(figsize=(10, 6))

            ax.barh(
                importance_df["Feature"],
                importance_df["Importance"]
            )

            ax.set_xlabel("Absolute Coefficient Value")
            ax.set_ylabel("Customer Features")
            ax.set_title("Top 10 Feature Importance")

            ax.invert_yaxis()

            st.pyplot(fig)
            plt.close(fig)

            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning(
                "Feature count does not match model coefficients."
            )

    else:
        st.warning(
            "The saved model does not expose Logistic Regression coefficients."
        )

    # Prediction History
    # --------------------------------

    st.divider()

    st.subheader("Prediction History")

    st.write(
        f"Total History Records: {len(combined_history)}"
    )

    st.dataframe(
        combined_history.tail(10),
        use_container_width=True,
        hide_index=True
    )

    # Download Prediction Report

    report_csv = combined_history.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction Report",
        data=report_csv,
        file_name="Customer_Churn_Prediction_Report.csv",
        mime="text/csv"
    )

    # Clear Prediction History

    if st.button("Clear Prediction History"):

        st.session_state.prediction_history = []
        st.session_state.batch_results = None

        st.rerun()
# --------------------------------
# Project Conclusion and Key Insights
# --------------------------------

st.divider()

st.header("📌 Project Conclusion")

st.write("""
This AI-Based Customer Churn Prediction system uses
Machine Learning to identify customers who are likely
to discontinue a company's services.

The Logistic Regression model predicts churn probability
and provides customer retention suggestions based on
the predicted risk level.
""")

st.subheader("💡 Key Insights")

st.markdown("""
- Customers with shorter tenure may have a higher churn risk.
- Monthly charges and total charges are useful prediction features.
- Customers on month-to-month contracts may show higher churn risk.
- Retention suggestions can help businesses plan customer engagement.
""")

st.subheader("🎯 Project Outcomes")

st.markdown("""
- Automated customer churn prediction.
- Identification of high-risk customers.
- Batch prediction for multiple customers.
- Visual analytics and model performance evaluation.
- Personalized rule-based retention recommendations.
""")

st.success(
    "The project demonstrates how Machine Learning "
    "can support data-driven customer retention decisions."
)

