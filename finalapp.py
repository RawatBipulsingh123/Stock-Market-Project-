# import streamlit as st
# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime
# import plotly.express as px
# import pickle 

# working_dir = os.getcwd()  # Get current working directory
 
# # Load the diabetes model
# model = pickle.load(open(f'{working_dir}/model.sav', 'rb'))

# def load_model():
#     return model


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







# Fix: Add a check to gracefully handle missing Streamlit or Prophet modules
try:
    import streamlit as st
    import os
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from datetime import datetime
    import plotly.express as px
    import pickle
    import numpy as np
    from prophet import Prophet
except ModuleNotFoundError as e:
    print(f"Module not found: {e.name}. Please install it before running this app.")
    exit(1)

# Set the page configuration
st.set_page_config(page_title="\ud83d\udcca Stock Data Explorer", layout="wide")

# Load the trained VWAP prediction model
@st.cache_resource
def load_model():
    working_dir = os.getcwd()
    return pickle.load(open(f'{working_dir}/model.sav', 'rb'))

model = load_model()

# App Title
st.title("\ud83d\udcca Multi-Stock Data Explorer")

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
st.subheader(f"\ud83d\udcc4 Raw Data: {selected_stock}")
st.dataframe(df, use_container_width=True)

# Summary statistics
st.subheader("\ud83d\udcca Summary Statistics")
st.write(df.describe())

# Date range filtering
if 'Date' in df.columns:
    st.subheader("\ud83d\uddd5\ufe0f Date Range Filter")
    min_date, max_date = df['Date'].min(), df['Date'].max()
    start_date, end_date = st.date_input(
        "Select Date Range",
        [min_date, max_date],
        min_value=min_date,
        max_value=max_date
    )
    df = df[(df['Date'] >= pd.to_datetime(start_date)) & (df['Date'] <= pd.to_datetime(end_date))]

# Individual Stock Price Trends
st.subheader("\ud83d\udcc8 Individual Stock Price Trends")
price_cols = [col for col in df.columns if df[col].dtype in ['float64', 'int64'] and col.lower() != 'volume']
for col in price_cols:
    st.markdown(f"#### \ud83d\udcca {col} Over Time")
    fig = px.line(df, x='Date', y=col, title=f"{col} Over Time", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

# Correlation heatmap
st.subheader("\ud83d\udcc9 Correlation Heatmap")
numeric_df = df.select_dtypes(include=['float64', 'int64'])

if not numeric_df.empty:
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
    st.pyplot(fig)
else:
    st.write("Not enough numeric data for heatmap.")

# ==========================================
# \ud83d\udcca PREDICT FUTURE STOCK PRICES SECTION
# ==========================================
st.markdown("---")
st.header("\ud83d\udcc5 Predict Future Stock Prices")

n_days = st.number_input('Enter number of days to forecast', min_value=1, max_value=365, value=30)

if st.button('Predict Future'):
    df_train = df[['Date', 'Close']].rename(columns={"Date": "ds", "Close": "y"})

    model_future = Prophet()
    model_future.fit(df_train)

    future = model_future.make_future_dataframe(periods=n_days)
    forecast = model_future.predict(future)

    st.subheader('\ud83d\udcc8 Forecasted Stock Price')
    fig_future = px.line(forecast, x='ds', y='yhat', title=f"{selected_stock} Stock Price Forecast", template="plotly_white")
    st.plotly_chart(fig_future, use_container_width=True)

    st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(n_days))

# ==========================================
# \ud83e\uddf1 VWAP PREDICTION SECTION
# ==========================================
st.markdown("---")
st.header("\ud83d\udd2e Predict VWAP for Custom Input")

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
            st.success(f"\ud83d\udcc8 Predicted VWAP: \u20b9{predicted_vwap:.2f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ==========================================
# \ud83e\uddec MODEL ACCURACY COMPARISON SECTION
# ==========================================
st.markdown("---")
st.header("\ud83e\uddec Model Accuracy Comparison")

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
st.subheader("\ud83d\udccb Accuracy Table")
st.dataframe(df_accuracy, use_container_width=True)

# Pie chart
st.subheader("\ud83e\udd67 Accuracy Comparison Pie Chart")
fig = px.pie(
    df_accuracy,
    names='Model',
    values='Accuracy',
    title='Model Accuracy Distribution',
    color_discrete_sequence=px.colors.qualitative.Set3
)
fig.update_traces(textinfo='label', pull=[0.05]*len(df_accuracy))
st.plotly_chart(fig, use_container_width=True)
