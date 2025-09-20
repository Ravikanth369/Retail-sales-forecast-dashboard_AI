import streamlit as st
import pandas as pd
import os
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from datetime import datetime
import plotly.express as px

st.set_page_config(page_title="Retail Sales Forecast Dashboard", layout="wide")
st.title("📊 Retail Sales Forecasting & Daily Updates")

# -------------------------------
# 1️⃣ Upload Historical Data (CSV/XLS)
# -------------------------------
st.sidebar.header("Upload Historical Data")
uploaded_file = st.sidebar.file_uploader("Choose a CSV or Excel file", type=['csv','xlsx'])

if uploaded_file:
    try:
        if uploaded_file.name.endswith('.csv'):
            # Use 'latin1' to handle special characters, skip bad lines
            raw_data = pd.read_csv(uploaded_file, encoding='latin1', on_bad_lines='skip')
        else:
            raw_data = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Error reading file: {e}")
        raw_data = None

    if raw_data is not None:
        st.subheader("Uploaded Data Preview")
        st.dataframe(raw_data.head())
        st.write("Descriptive Statistics:")
        st.dataframe(raw_data.describe(include='all'))


# -------------------------------
# 2️⃣ Daily Sales Input
# -------------------------------
st.sidebar.header("Add Today's Sales")
new_date = st.sidebar.date_input("Date", datetime.today())
new_sales = st.sidebar.number_input("Sales Amount", min_value=0)
new_category = st.sidebar.text_input("Category", value="General")
new_store = st.sidebar.text_input("Store", value="Main")

feature_file = 'outputs/feature_engineered_sales.csv'
os.makedirs('outputs', exist_ok=True)

if st.sidebar.button("Add Entry"):
    new_row = pd.DataFrame({
        'ds':[pd.to_datetime(new_date)],
        'Sales':[new_sales],
        'Category':[new_category],
        'Store':[new_store]
    })

    # Load existing CSV safely
    if os.path.exists(feature_file):
        df_features = pd.read_csv(feature_file)
        
        # Detect date column and rename to 'ds'
        for col in ['ds','Date','date']:
            if col in df_features.columns:
                df_features.rename(columns={col:'ds'}, inplace=True)
                break
        else:
            df_features['ds'] = pd.to_datetime(df_features.iloc[:,0], errors='coerce')
        
        df_features['ds'] = pd.to_datetime(df_features['ds'], errors='coerce')
        df_features = pd.concat([df_features, new_row], ignore_index=True)
    else:
        df_features = new_row

    # Feature Engineering
    df_features['year'] = df_features['ds'].dt.year
    df_features['month'] = df_features['ds'].dt.month
    df_features['day'] = df_features['ds'].dt.day
    df_features['dayofweek'] = df_features['ds'].dt.dayofweek
    df_features['is_weekend'] = df_features['dayofweek'].isin([5,6]).astype(int)

    for lag in [7,14,28]:
        df_features[f'lag_{lag}'] = df_features['Sales'].shift(lag).fillna(0)

    df_features['rolling_7'] = df_features['Sales'].rolling(7).mean().shift(1).fillna(0)
    df_features['rolling_30'] = df_features['Sales'].rolling(30).mean().shift(1).fillna(0)

    try:
        import holidays
        hol = holidays.CountryHoliday('IN')
        df_features['is_holiday'] = df_features['ds'].apply(lambda d: 1 if d in hol else 0)
    except:
        df_features['is_holiday'] = 0

    df_features.to_csv(feature_file, index=False)
    st.success("Today's sales added, features updated!")

# -------------------------------
# 3️⃣ Load Features and Forecast
# -------------------------------
if os.path.exists(feature_file):
    df_features = pd.read_csv(feature_file)

    # Ensure date column is ds
    for col in ['ds','Date','date']:
        if col in df_features.columns:
            df_features.rename(columns={col:'ds'}, inplace=True)
            break

    df_features['ds'] = pd.to_datetime(df_features['ds'], errors='coerce')

    # Prophet Forecast
    df_prophet = df_features[['ds','Sales']].rename(columns={'Sales':'y'})
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
    try:
        model.add_country_holidays(country_name='IN')
    except:
        pass
    model.fit(df_prophet)

    future = model.make_future_dataframe(periods=90)
    forecast = model.predict(future)
    forecast_file = 'outputs/prophet_forecast.csv'
    forecast[['ds','yhat','yhat_lower','yhat_upper']].to_csv(forecast_file, index=False)

    merged = pd.merge(df_prophet, forecast[['ds','yhat']], how='outer', on='ds')

    # -------------------------------
    # 4️⃣ Filters
    # -------------------------------
    st.sidebar.header("Filters")
    start_date = st.sidebar.date_input("Start Date", merged['ds'].min())
    end_date = st.sidebar.date_input("End Date", merged['ds'].max())
    filtered_df = merged[(merged['ds'] >= pd.to_datetime(start_date)) & 
                         (merged['ds'] <= pd.to_datetime(end_date))]

    if 'Category' in df_features.columns:
        categories = st.sidebar.multiselect("Category", df_features['Category'].unique(), default=df_features['Category'].unique())
        filtered_df = filtered_df[filtered_df['ds'].isin(df_features[df_features['Category'].isin(categories)]['ds'])]

    if 'Store' in df_features.columns:
        stores = st.sidebar.multiselect("Store", df_features['Store'].unique(), default=df_features['Store'].unique())
        filtered_df = filtered_df[filtered_df['ds'].isin(df_features[df_features['Store'].isin(stores)]['ds'])]

    # -------------------------------
    # 5️⃣ Toggle Actual vs Forecast
    # -------------------------------
    show_actual = st.sidebar.checkbox("Show Actual Sales", value=True)
    plot_columns = ['yhat']
    if show_actual and 'y' in filtered_df.columns:
        plot_columns.append('y')

    # -------------------------------
    # 6️⃣ Plotly Chart
    # -------------------------------
    fig = px.line(filtered_df, x='ds', y=plot_columns, labels={'ds':'Date','value':'Sales'}, title='Actual vs Forecasted Sales')
    fig.update_traces(mode='lines+markers')
    st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # 7️⃣ KPIs
    # -------------------------------
    if 'y' in filtered_df.columns and filtered_df['y'].notna().any():
        latest_actual = filtered_df['y'].dropna().iloc[-1]
        next_month_forecast = filtered_df['yhat'].tail(30).sum()
        avg_last_30 = filtered_df['yhat'].tail(30).mean()
    else:
        latest_actual = 'N/A'
        next_month_forecast = filtered_df['yhat'].tail(30).sum()
        avg_last_30 = filtered_df['yhat'].tail(30).mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Latest Actual Sales", f"{latest_actual:,.0f}" if isinstance(latest_actual,(int,float)) else "N/A")
    col2.metric("Next Month Forecast", f"{next_month_forecast:,.0f}")
    col3.metric("Average Sales (Last 30 days)", f"{avg_last_30:,.0f}")

    # -------------------------------
    # 8️⃣ Forecast Accuracy
    # -------------------------------
    if 'y' in filtered_df.columns and filtered_df['y'].notna().any():
        y_true = filtered_df['y'].dropna()
        y_pred = filtered_df.loc[y_true.index,'yhat']
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred)/y_true))*100

        st.subheader("Forecast Accuracy Metrics")
        st.write(f"MAE: {mae:.2f}")
        st.write(f"RMSE: {rmse:.2f}")
        st.write(f"MAPE: {mape:.2f}%")

    # -------------------------------
    # 9️⃣ Insights
    # -------------------------------
    st.write("📌 Insights & Recommendations:")
    st.write("- Monitor peak sales periods and holidays for stock planning")
    st.write("- Forecast trends help optimize inventory and promotions")
    st.write("- Staff can input daily sales to see updated KPIs and forecasts")
