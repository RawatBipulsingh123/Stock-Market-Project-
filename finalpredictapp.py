# import streamlit as st
# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime
# import plotly.express as px
# import pickle
# import numpy as np


# # st.set_page_config(page_title="📊 Stock Data Explorer", layout="wide")


# # Get current working directory
# working_dir = os.getcwd()

# # Load the trained VWAP prediction model
# @st.cache_resource
# def load_model():
#     return pickle.load(open(f'{working_dir}/model.sav', 'rb'))

# model = load_model()

# # Set the page configuration
# st.set_page_config(page_title="📊 Stock Data Explorer", layout="wide")

# # App Title
# st.title("📊 Multi-Stock Data Explorer")

# # Sidebar - Stock selection
# st.sidebar.header("Select Stock")
# stock_files = {
#     "Adani Ports": "ADANIPORTS.csv",
#     "Asian Paint": "ASIANPAINT.csv",
#     "Axis Bank": "AXISBANK.csv",
#     "Bajaj Finance": "BAJFINANCE.csv",
#     "Coal India": "COALINDIA.csv",
#     "HDFC": "HDFC.csv",
#     "Hero MotoCorp": "HEROMOTOCO.csv",
#     "Tata Motors": "TATAMOTORS.csv",
#     "Tata Steel": "TATAMOTORS.csv",
#     "Titan": "TITAN.csv"
# }

# selected_stock = st.sidebar.selectbox("Choose a company", list(stock_files.keys()))

# # Load data
# @st.cache_data
# def load_data(file_name):
#     df = pd.read_csv(file_name)
#     if 'Date' in df.columns:
#         df['Date'] = pd.to_datetime(df['Date'])
#         df = df.sort_values('Date')
#     return df

# df = load_data(stock_files[selected_stock])

# # Show raw data
# st.subheader(f"📄 Raw Data: {selected_stock}")
# st.dataframe(df, use_container_width=True)

# # Summary statistics
# st.subheader("📊 Summary Statistics")
# st.write(df.describe())

# # Date range filtering
# if 'Date' in df.columns:
#     st.subheader("📅 Date Range Filter")
#     min_date, max_date = df['Date'].min(), df['Date'].max()
#     start_date, end_date = st.date_input(
#         "Select Date Range",
#         [min_date, max_date],
#         min_value=min_date,
#         max_value=max_date
#     )
#     df = df[(df['Date'] >= pd.to_datetime(start_date)) & (df['Date'] <= pd.to_datetime(end_date))]

# # Individual Stock Price Trends
# st.subheader("📈 Individual Stock Price Trends")
# price_cols = [col for col in df.columns if df[col].dtype in ['float64', 'int64'] and col.lower() != 'volume']
# for col in price_cols:
#     st.markdown(f"#### 📊 {col} Over Time")
#     fig = px.line(df, x='Date', y=col, title=f"{col} Over Time", template="plotly_white")
#     st.plotly_chart(fig, use_container_width=True)

# # Correlation heatmap
# st.subheader("📉 Correlation Heatmap")
# numeric_df = df.select_dtypes(include=['float64', 'int64'])

# if not numeric_df.empty:
#     corr = numeric_df.corr()
#     fig, ax = plt.subplots(figsize=(10, 6))
#     sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
#     st.pyplot(fig)
# else:
#     st.write("Not enough numeric data for heatmap.")







# # ==========================================
# # 🔮 MODEL ACCURACY COMPARISON SECTION
# # ==========================================
# st.markdown("---")
# st.header("🧠 Model Accuracy Comparison")

# model_accuracies = {
#     "Linear Regression": 0.84,
#     "Gradient Boosting": 0.91,
#     "XGBoost": 0.93
# }

# df_accuracy = pd.DataFrame({
#     'Model': list(model_accuracies.keys()),
#     'Accuracy': list(model_accuracies.values())
# })

# # Show accuracy table
# st.subheader("📋 Accuracy Table")
# st.dataframe(df_accuracy, use_container_width=True)

# # Pie chart
# st.subheader("🥧 Accuracy Comparison Pie Chart")
# fig = px.pie(
#     df_accuracy,
#     names='Model',
#     values='Accuracy',
#     title='Model Accuracy Distribution',
#     color_discrete_sequence=px.colors.qualitative.Set3
# )
# fig.update_traces(textinfo='label+percent', pull=[0.05]*len(df_accuracy))
# st.plotly_chart(fig, use_container_width=True)

# # ==========================================
# # 🧮 VWAP PREDICTION SECTION
# # ==========================================
# st.markdown("---")
# st.header("🔮 Predict VWAP for Custom Input")

# st.markdown("Enter the stock values below to predict the VWAP using the trained model:")

# with st.form("vwap_form"):
#     prev_close = st.number_input("Prev Close", min_value=0.0, format="%.2f")
#     open_price = st.number_input("Open", min_value=0.0, format="%.2f")
#     high = st.number_input("High", min_value=0.0, format="%.2f")
#     low = st.number_input("Low", min_value=0.0, format="%.2f")
#     last = st.number_input("Last", min_value=0.0, format="%.2f")
#     close = st.number_input("Close", min_value=0.0, format="%.2f")
#     volume = st.number_input("Volume", min_value=0)

#     submitted = st.form_submit_button("Predict VWAP")

#     if submitted:
#         input_data = np.array([[prev_close, open_price, high, low, last, close, volume]])
#         try:
#             predicted_vwap = model.predict(input_data)[0]
#             st.success(f"📈 Predicted VWAP: ₹{predicted_vwap:.2f}")
#         except Exception as e:
#             st.error(f"Prediction failed: {e}")

import streamlit as st
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.express as px
import pickle
import numpy as np

# Set the page configuration
st.set_page_config(page_title="📊 Stock Data Explorer", layout="wide")

# Load the trained VWAP prediction model
@st.cache_resource
def load_model():
    working_dir = os.getcwd()
    return pickle.load(open(f'{working_dir}/model.sav', 'rb'))

model = load_model()

# App Title
st.title("📊 Multi-Stock Data Explorer")

# Sidebar - Stock selection
st.sidebar.header("Select Stock")
stock_files = {
    "Adani Ports": "ADANIPORTS.csv",
    "Asian Paint": "ASIANPAINT.csv",
    "Axis Bank": "AXISBANK.csv",
    "Bajaj Finance": "BAJFINANCE.csv",
    "Coal India": "COALINDIA.csv",
    "HDFC": "HDFC.csv",
    "Hero MotoCorp": "HEROMOTOCO.csv",
    "Tata Motors": "TATAMOTORS.csv",
    "Tata Steel": "TATAMOTORS.csv",
    "Titan": "TITAN.csv"
}

selected_stock = st.sidebar.selectbox("Choose a company", list(stock_files.keys()))

# Load data
@st.cache_data
def load_data(file_name):
    df = pd.read_csv(file_name)
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
    return df

df = load_data(stock_files[selected_stock])

# Show raw data
st.subheader(f"📄 Raw Data: {selected_stock}")
st.dataframe(df, use_container_width=True)

# Summary statistics
st.subheader("📊 Summary Statistics")
st.write(df.describe())

# Date range filtering
if 'Date' in df.columns:
    st.subheader("📅 Date Range Filter")
    min_date, max_date = df['Date'].min(), df['Date'].max()
    start_date, end_date = st.date_input(
        "Select Date Range",
        [min_date, max_date],
        min_value=min_date,
        max_value=max_date
    )
    df = df[(df['Date'] >= pd.to_datetime(start_date)) & (df['Date'] <= pd.to_datetime(end_date))]

# Individual Stock Price Trends
st.subheader("📈 Individual Stock Price Trends")
price_cols = [col for col in df.columns if df[col].dtype in ['float64', 'int64'] and col.lower() != 'volume']
for col in price_cols:
    st.markdown(f"#### 📊 {col} Over Time")
    fig = px.line(df, x='Date', y=col, title=f"{col} Over Time", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

# Correlation heatmap
st.subheader("📉 Correlation Heatmap")
numeric_df = df.select_dtypes(include=['float64', 'int64'])

if not numeric_df.empty:
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
    st.pyplot(fig)
else:
    st.write("Not enough numeric data for heatmap.")

# ==========================================
# 🧮 VWAP PREDICTION SECTION
# ==========================================
st.markdown("---")
st.header("🔮 Predict VWAP for Custom Input")

st.markdown("Enter the stock values below to predict the VWAP using the trained model:")

with st.form("vwap_form"):
    prev_close = st.number_input("Prev Close", min_value=0.0, format="%.2f")
    open_price = st.number_input("Open", min_value=0.0, format="%.2f")
    high = st.number_input("High", min_value=0.0, format="%.2f")
    low = st.number_input("Low", min_value=0.0, format="%.2f")
    last = st.number_input("Last", min_value=0.0, format="%.2f")
    close = st.number_input("Close", min_value=0.0, format="%.2f")
    volume = st.number_input("Volume", min_value=0)

    submitted = st.form_submit_button("Predict VWAP")

    if submitted:
        input_data = np.array([[prev_close, open_price, high, low, last, close, volume]])
        try:
            predicted_vwap = model.predict(input_data)[0]
            st.success(f"📈 Predicted VWAP: ₹{predicted_vwap:.2f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ==========================================
# 📊 MODEL ACCURACY COMPARISON SECTION (Moved to End)
# ==========================================
st.markdown("---")
st.header("🧠 Model Accuracy Comparison")

model_accuracies = {
    "Linear Regression": 0.84,
    "Gradient Boosting": 0.91,
    "XGBoost": 0.93
}

df_accuracy = pd.DataFrame({
    'Model': list(model_accuracies.keys()),
    'Accuracy': list(model_accuracies.values())
})

# Show accuracy table
st.subheader("📋 Accuracy Table")
st.dataframe(df_accuracy, use_container_width=True)

# Pie chart
st.subheader("🥧 Accuracy Comparison Pie Chart")
fig = px.pie(
    df_accuracy,
    names='Model',
    values='Accuracy',
    title='Model Accuracy Distribution',
    color_discrete_sequence=px.colors.qualitative.Set3
)
fig.update_traces(textinfo='label', pull=[0.05]*len(df_accuracy))
st.plotly_chart(fig, use_container_width=True)
