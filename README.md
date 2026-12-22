\# Customer Churn Prediction



A machine learning web app that predicts customer churn and provides

rule-based retention recommendations using Logistic Regression and Streamlit.



\## Live Demo

https://customer-churn-prediction-7043.streamlit.app/



\## Features

\- Single customer churn prediction

\- Churn probability and risk classification

\- Personalized retention recommendations

\- Batch CSV prediction

\- Customer analytics dashboard

\- Feature importance visualization

\- Prediction history and downloadable reports



\## Technologies

\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Streamlit

\- Matplotlib



\## Model Performance

Held-out test dataset results at a 0.50 classification threshold:



| Metric | Score |

|---|---:|

| Accuracy | 74.02% |

| Churn Precision | 51% |

| Churn Recall | 79% |

| Churn F1-Score | 0.62 |

| ROC-AUC | 0.841 |



\## Run Locally



Install dependencies:



&#x20;   pip install -r requirements.txt



Start the application:



&#x20;   python -m streamlit run app.py



\## Dataset

The project uses the IBM Telco Customer Churn dataset

with 7,043 customer records.

