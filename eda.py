import pandas as pd

df = pd.read_excel('processed_non_scaler.xlsx') 

# Phân tích thống kê mô tả
def analyze_statistics(df):
    # 2.2.1. Tổng doanh số
    total_sales = df['Total_Amount'].sum()
    print(f"Tổng doanh số: {total_sales}")

    # 2.2.2. Trung bình giá trị giao dịch
    avg_transaction_value = df['Total_Amount'].mean() / df['Total_Purchases'].mean()
    print(f"Trung bình giá trị giao dịch: {avg_transaction_value:.2f}")

    # 2.2.3. Tần suất giao dịch
    purchase_frequency = df['Total_Purchases'].mean()
    print(f"Tần suất giao dịch: {purchase_frequency:.2f}")

    # 2.2.4. Tỷ lệ churn
    churn_rate = df['Churned'].mean() * 100  # Tính tỷ lệ churn phần trăm
    print(f"Tỷ lệ churn: {churn_rate:.2f}%")

def main():
    analyze_statistics(df)
    
main()
