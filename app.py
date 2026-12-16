import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf

# data = yf.download("HDFCBANK.NS", start="2022-01-01", end="2030-01-01")
# print(data.head())


# Set the page title
st.set_page_config(page_title="HDFC Stock Analysis", layout="wide")

# Title of the app
st.title("📈 HDFC Stock Data Explorer")

# Load the data
@st.cache_data
def load_data():
    return pd.read_csv("HDFC.csv")

df = load_data()

# Show the raw data
st.subheader("Raw Data")
st.dataframe(df)

# Display basic stats
st.subheader("Summary Statistics")
st.write(df.describe())

# Date range filter
if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    min_date, max_date = df['Date'].min(), df['Date'].max()
    start_date, end_date = st.date_input("Select Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

    mask = (df['Date'] >= pd.to_datetime(start_date)) & (df['Date'] <= pd.to_datetime(end_date))
    df = df.loc[mask]

# Line chart for stock prices
st.subheader("Stock Price Over Time")
price_col = st.selectbox("Select Price Column", [col for col in df.columns if df[col].dtype in ['float64', 'int64']])
st.line_chart(df.set_index('Date')[price_col])

# Correlation heatmap
st.subheader("Correlation Heatmap")
numeric_df = df.select_dtypes(include=['float64', 'int64'])
corr = numeric_df.corr()

fig, ax = plt.subplots()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
st.pyplot(fig)


# # data = yf.download("HDFCBANK.NS", start="2022-01-01", end="2030-01-01")
# # print(data.head())


# # Set the page title
# st.set_page_config(page_title="TITAN Stock Analysis", layout="wide")

# # Title of the app
# st.title("📈 TITAN Stock Data Explorer")

# # Load the data
# @st.cache_data
# def load_data():
#     return pd.read_csv("TITAN.csv")

# df = load_data()

# # Show the raw data
# st.subheader("Raw Data")
# st.dataframe(df)

# # Display basic stats
# st.subheader("Summary Statistics")
# st.write(df.describe())

# # Date range filter
# if 'Date' in df.columns:
#     df['Date'] = pd.to_datetime(df['Date'])
#     df = df.sort_values('Date')
#     min_date, max_date = df['Date'].min(), df['Date'].max()
#     start_date, end_date = st.date_input("Select Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

#     mask = (df['Date'] >= pd.to_datetime(start_date)) & (df['Date'] <= pd.to_datetime(end_date))
#     df = df.loc[mask]

# # Line chart for stock prices
# st.subheader("Stock Price Over Time")
# price_col = st.selectbox("Select Price Column", [col for col in df.columns if df[col].dtype in ['float64', 'int64']])
# st.line_chart(df.set_index('Date')[price_col])

# # Correlation heatmap
# st.subheader("Correlation Heatmap")
# numeric_df = df.select_dtypes(include=['float64', 'int64'])
# corr = numeric_df.corr()

# fig, ax = plt.subplots()
# sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
# st.pyplot(fig)




# import streamlit as st
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import plotly.express as px
# from datetime import datetime

# # ✅ Page config – MUST BE FIRST
# st.set_page_config(page_title="📊 Stock Data & Model Accuracy Explorer", layout="wide")

# # 🎯 Main Title
# st.title("📊 Multi-Stock Data Explorer")

# # 📁 Sidebar - Stock selection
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
#     "Tata Steel": "TATASTEEL.csv",   # ✅ Fixed: it was pointing to TATAMOTORS.csv before
#     "Titan": "TITAN.csv"
# }

# selected_stock = st.sidebar.selectbox("📌 Choose a company", list(stock_files.keys()))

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



# # ==========================================
# # 🔮 MODEL ACCURACY COMPARISON SECTION
# # ==========================================

# st.markdown("---")
# st.header("🧠 Model Accuracy Comparison")

# # 🔢 Example accuracy values – replace with actual model scores
# model_accuracies = {
#     "Linear Regression": 0.84,
#     "Gradient Boosting": 0.91,
#     "XGBoost": 0.93
# }

# # Convert to DataFrame
# df_accuracy = pd.DataFrame({
#     'Model': list(model_accuracies.keys()),
#     'Accuracy': list(model_accuracies.values())
# })

# # Show accuracy table
# st.subheader("📋 Accuracy Table")
# st.dataframe(df_accuracy, use_container_width=True)

# # 🥧 Interactive pie chart
# st.subheader("🥧 Accuracy Comparison Pie Chart")
# fig = px.pie(
#     df_accuracy,
#     names='Model',
#     values='Accuracy',
#     title='Model Accuracy Distribution',
#     color_discrete_sequence=px.colors.qualitative.Set3
# )
# fig.update_traces(textinfo='label', pull=[0.05, 0.05, 0.1])
# st.plotly_chart(fig, use_container_width=True)

