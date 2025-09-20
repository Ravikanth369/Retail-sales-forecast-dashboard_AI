import pandas as pd
from prophet import Prophet

def train_prophet(data_path: str, output_path: str):
    df = pd.read_csv(data_path, parse_dates=['Date'])
    dfp = df.rename(columns={'Date':'ds','Sales':'y'})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True)
    m.add_country_holidays(country_name='US')
    m.fit(dfp)
    future = m.make_future_dataframe(periods=90)
    forecast = m.predict(future)
    forecast[['ds','yhat','yhat_lower','yhat_upper']].to_csv(output_path, index=False)
    print("Forecast saved to", output_path)

if __name__ == "__main__":
    train_prophet('../data/sales.csv', '../outputs/prophet_forecast.csv')
