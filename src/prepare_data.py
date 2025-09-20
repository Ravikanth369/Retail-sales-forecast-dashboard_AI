import pandas as pd
import holidays

def prepare_sales_data(file_path: str, country: str = 'IN'):
    df = pd.read_csv(file_path, parse_dates=['Date'])
    daily = df.groupby('Date').agg({'Sales':'sum'}).reset_index()
    hol = holidays.CountryHoliday(country)
    daily['is_holiday'] = daily['Date'].apply(lambda d: 1 if d in hol else 0)
    return daily

if __name__ == "__main__":
    sales = prepare_sales_data('../data/sales.csv')
    print(sales.head())
