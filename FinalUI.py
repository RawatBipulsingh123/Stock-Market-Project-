# import streamlit as st
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime
# import plotly.express as px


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

# # Line chart for price
# # st.subheader("📈 Stock Price Over Time")
# # price_cols = [col for col in df.columns if df[col].dtype in ['float64', 'int64'] and col.lower() != 'volume']
# # price_col = st.selectbox("Select Price Column", price_cols)
# # st.line_chart(df.set_index('Date')[price_col])
# st.subheader("📈 Individual Stock Price Trends")

# # Get all numeric price columns except 'volume'
# price_cols = [col for col in df.columns if df[col].dtype in ['float64', 'int64'] and col.lower() != 'volume']

# # Loop through each column and plot a separate chart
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


# import streamlit as st
# import plotly.express as px

# # Set Streamlit page config
# st.set_page_config(page_title="📊 Model Accuracy Comparison", layout="centered")

# # Page title
# st.title("🧠 Model Accuracy Comparison")

# # Example accuracy scores – replace these with your actual values
# model_accuracies = {
#     "Linear Regression": 0.84,
#     "Gradient Boosting": 0.91,
#     "XGBoost": 0.93
# }

# # Convert to DataFrame for Plotly
# import pandas as pd
# df_accuracy = pd.DataFrame({
#     'Model': list(model_accuracies.keys()),
#     'Accuracy': list(model_accuracies.values())
# })

# # Display table
# st.subheader("📋 Accuracy Table")
# st.dataframe(df_accuracy, use_container_width=True)

# # Create interactive pie chart with Plotly
# st.subheader("🥧 Accuracy Comparison Pie Chart")
# fig = px.pie(
#     df_accuracy,
#     names='Model',
#     values='Accuracy',
#     title='Model Accuracy Distribution',
#     color_discrete_sequence=px.colors.qualitative.Set3
# )
# fig.update_traces(textinfo='percent+label', pull=[0.05, 0.05, 0.1])
# st.plotly_chart(fig, use_container_width=True)

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from datetime import datetime

# ✅ Page config – MUST BE FIRST
st.set_page_config(page_title="📊 Stock Data & Model Accuracy Explorer", layout="wide")

# 🎯 Main Title
st.title("📊 Multi-Stock Data Explorer")

# 📁 Sidebar - Stock selection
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
    "Tata Steel": "TATASTEEL.csv",   # ✅ Fixed: it was pointing to TATAMOTORS.csv before
    "Titan": "TITAN.csv"
}

selected_stock = st.sidebar.selectbox("📌 Choose a company", list(stock_files.keys()))

# ✅ Load data function
@st.cache_data
def load_data(file_name):
    df = pd.read_csv(file_name)
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
    return df

# 📦 Load selected stock data
df = load_data(stock_files[selected_stock])

# 🧾 Show raw data
st.subheader(f"📄 Raw Data: {selected_stock}")
st.dataframe(df, use_container_width=True)

# 📊 Summary statistics
st.subheader("📊 Summary Statistics")
st.write(df.describe())

# 📅 Date range filtering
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

# 📈 Individual Stock Price Trends
st.subheader("📈 Individual Stock Price Trends")
price_cols = [col for col in df.columns if df[col].dtype in ['float64', 'int64'] and col.lower() != 'volume']
for col in price_cols:
    st.markdown(f"#### 📊 {col} Over Time")
    fig = px.line(df, x='Date', y=col, title=f"{col} Over Time", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

# 🔥 Correlation heatmap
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
# 🔮 MODEL ACCURACY COMPARISON SECTION
# ==========================================

st.markdown("---")
st.header("🧠 Model Accuracy Comparison")

# 🔢 Example accuracy values – replace with actual model scores
model_accuracies = {
    "Linear Regression": 0.84,
    "Gradient Boosting": 0.91,
    "XGBoost": 0.93
}

# Convert to DataFrame
df_accuracy = pd.DataFrame({
    'Model': list(model_accuracies.keys()),
    'Accuracy': list(model_accuracies.values())
})

# Show accuracy table
st.subheader("📋 Accuracy Table")
st.dataframe(df_accuracy, use_container_width=True)

# 🥧 Interactive pie chart
st.subheader("🥧 Accuracy Comparison Pie Chart")
fig = px.pie(
    df_accuracy,
    names='Model',
    values='Accuracy',
    title='Model Accuracy Distribution',
    color_discrete_sequence=px.colors.qualitative.Set3
)
fig.update_traces(textinfo='label', pull=[0.05, 0.05, 0.1])
st.plotly_chart(fig, use_container_width=True)
