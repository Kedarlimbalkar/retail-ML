import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# --- Page Configuration ---
st.set_page_config(page_title="Retail Sales Forecasting", layout="wide")

st.title("📊 Retail Store Optimization & Demand Forecasting")
st.markdown("""
This application predicts weekly sales for different retail departments using an XGBoost regression model.
It also provides insights into historical sales trends for the selected store and department.
""")

# --- Helper Functions ---
@st.cache_data
def load_data():
    stores = pd.read_csv('stores data-set.csv')
    features = pd.read_csv('Features data set.csv')
    sales = pd.read_csv('sales data-set.csv')
    
    # Preprocessing Dates
    features['Date'] = pd.to_datetime(features['Date'], dayfirst=True)
    sales['Date'] = pd.to_datetime(sales['Date'], dayfirst=True)
    
    return stores, features, sales

@st.cache_resource
def load_model():
    with open('retail_sales_xgboost_model.pkl', 'rb') as f:
        package = pickle.load(f)
    return package

# Load data and model
try:
    stores, features_df, sales_df = load_data()
    model_package = load_model()
    model = model_package['model']
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# --- Sidebar Inputs ---
st.sidebar.header("User Input Parameters")

# Store Selection
store_id = st.sidebar.selectbox("Select Store ID", sorted(stores['Store'].unique()))
store_details = stores[stores['Store'] == store_id].iloc[0]
store_type = store_details['Type']
store_size = store_details['Size']

# Department Selection
available_depts = sorted(sales_df[sales_df['Store'] == store_id]['Dept'].unique())
dept_id = st.sidebar.selectbox("Select Department ID", available_depts)

# Date Selection
selected_date = st.sidebar.date_input("Select Date for Prediction", 
                                     value=datetime(2012, 10, 26),
                                     min_value=datetime(2010, 2, 5),
                                     max_value=datetime(2013, 7, 26))

# Process Date features
dt = pd.to_datetime(selected_date)
month = dt.month
week = dt.isocalendar()[1]

# Extract CPI, Unemployment, and Holiday status from features dataset for the selected date/store
# If date is not found exactly, we take the closest record
date_features = features_df[(features_df['Store'] == store_id) & (features_df['Date'] == pd.Timestamp(dt))]

if not date_features.empty:
    cpi = date_features.iloc[0]['CPI']
    unemployment = date_features.iloc[0]['Unemployment']
    is_holiday = date_features.iloc[0]['IsHoliday']
else:
    # Fallback to latest available for that store if date is outside range
    latest = features_df[features_df['Store'] == store_id].sort_values('Date').iloc[-1]
    cpi = latest['CPI']
    unemployment = latest['Unemployment']
    is_holiday = False
    st.sidebar.warning("Selected date not in feature dataset. Using default/latest economic indicators.")

# Display Store Info in Sidebar
st.sidebar.info(f"""
**Store Context:**
- Type: {store_type}
- Size: {store_size}
- Is Holiday: {is_holiday}
""")

# --- Main Dashboard ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Prediction Input Features")
    input_data = pd.DataFrame({
        'Store': [store_id],
        'Dept': [dept_id],
        'IsHoliday': [1 if is_holiday else 0],
        'Size': [store_size],
        'Month': [month],
        'Week': [week],
        'CPI': [cpi],
        'Unemployment': [unemployment]
    })
    st.table(input_data)

    if st.button('Predict Weekly Sales'):
        # Prepare features in the exact order model expects
        feature_order = model_package['features']
        final_input = input_data[feature_order]
        
        # Prediction
        log_prediction = model.predict(final_input)[0]
        
        # Inverse transform (log1p -> expm1)
        actual_prediction = np.expm1(log_prediction)
        
        st.success(f"### Predicted Weekly Sales: ${actual_prediction:,.2f}")
        st.balloons()

with col2:
    st.subheader("Historical Sales Trend")
    # Filter historical data
    hist_data = sales_df[(sales_df['Store'] == store_id) & (sales_df['Dept'] == dept_id)].sort_values('Date')
    
    if not hist_data.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.lineplot(data=hist_data, x='Date', y='Weekly_Sales', ax=ax, marker='o', color='teal')
        ax.set_title(f"Historical Sales for Store {store_id}, Dept {dept_id}")
        ax.grid(True, linestyle='--', alpha=0.7)
        st.pyplot(fig)
    else:
        st.write("No historical data available for this specific Store/Dept combination.")

# --- Bottom Section: Data Overview ---
st.divider()
st.subheader("Store & Market Data Overview")
tab1, tab2 = st.tabs(["Store Distribution", "Economic Factors"])

with tab1:
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.countplot(data=stores, x='Type', palette='viridis', ax=ax2)
    ax2.set_title("Distribution of Store Types")
    st.pyplot(fig2)

with tab2:
    st.write(f"Economic trends for Store {store_id}:")
    store_economic = features_df[features_df['Store'] == store_id]
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=store_economic, x='Date', y='CPI', label='CPI', ax=ax3)
    ax3_twin = ax3.twinx()
    sns.lineplot(data=store_economic, x='Date', y='Unemployment', color='red', label='Unemployment', ax=ax3_twin)
    ax3.set_title("CPI and Unemployment Trends")
    st.pyplot(fig3)