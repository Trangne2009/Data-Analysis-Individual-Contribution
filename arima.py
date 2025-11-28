import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Load data from Excel file
df = pd.read_excel('processed_non_scaler.xlsx')

# Convert to DataFrame
daily_sales = pd.DataFrame(df)

daily_sales['Month'] = daily_sales['Month']  
"""
# Print out the data to check
print("Daily Sales Data:")
print(daily_sales.head())

# ARIMA model
model = ARIMA(daily_sales['Total_Amount'], order=(5, 1, 0))  # (p, d, q) can be adjusted
results = model.fit()

# Forecast
forecast_steps = 12  # Number of future months to forecast
forecast = results.forecast(steps=forecast_steps)

# Print the forecasted values
print("Forecasted values:")
print(forecast)"""

# Group by 'Year' and 'Month' to get total sales per month for each year
monthly_sales = daily_sales.groupby(['Year', 'Month'])['Total_Amount'].sum().reset_index()

# ARIMA model for monthly sales grouped by Year and Month
model = ARIMA(monthly_sales['Total_Amount'], order=(5, 1, 0))  # (p, d, q) can be adjusted
results = model.fit()

# Forecast for the next 12 months
forecast_steps = 8
forecast = results.forecast(steps=forecast_steps)

# Print the forecasted values
print("Forecasted monthly values:")
print(forecast)

# Plot the original and forecasted data
plt.figure(figsize=(10, 6))

# Plot the actual monthly sales with separate colors for different years if needed
for year, group in monthly_sales.groupby('Year'):
    plt.plot(group['Month'], group['Total_Amount'], linewidth=2, label=f'Actual Sales {year}')

# Forecast plot
plt.plot(np.arange(5, 13), forecast, linestyle='--', color='r', linewidth=2, label='Forecast')

plt.title('ARIMA Forecast Based on Monthly Sales')
plt.xlabel('Month')
plt.ylabel('Total Amount')
plt.xticks(np.arange(1, 13))  # Set ticks from 1 to 12 for months
plt.legend()
plt.grid(True)
plt.show()



