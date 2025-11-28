from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import pandas as pd

# Đọc dữ liệu
df = pd.read_excel('processed_offical.xlsx')

# Lấy các giá trị độc nhất từ Product_Brand, Product_Type, và Product_Category
product_brand_values = df['Product_Brand'].unique()
product_type_values = df['Product_Type'].unique()
product_category_values = df['Product_Category'].unique()

# Tạo bảng ánh xạ Product_Brand, Product_Type, Product_Category
product_brand_mapping = {val: idx for idx, val in enumerate(product_brand_values)}
product_category_mapping = {val: idx for idx, val in enumerate(product_category_values)}
product_type_mapping = {val: idx for idx, val in enumerate(product_type_values) if pd.notna(val)}

print(f"Product_Brand Mapping: {product_brand_mapping}")
print(f"Product_Type Mapping: {product_type_mapping}")
print(f"Product_Category Mapping: {product_category_mapping}")

# Ánh xạ cột Product_Brand, Product_Type, Product_Category sang chỉ số
df['Product_Brand'] = df['Product_Brand'].map(product_brand_mapping)
df['Product_Type'] = df['Product_Type'].map(product_type_mapping)
df['Product_Category'] = df['Product_Category'].map(product_category_mapping)

# Danh sách cặp cột cần xử lý
column_pairs = [
    ('Product_Category', 'Product_Brand'),
    ('Product_Category', 'Product_Type'),
    ('Product_Brand', 'Product_Type'),
]

# Kết quả lưu trữ
results = []

# Chọn luật tốt nhất
def select_best_rules(rules, metric='lift', n_best=5):
    if rules.empty:
        return None
    best_rules = rules.nlargest(n_best, metric)
    return best_rules

# Hàm decode itemset
def decode_itemset(itemset, brand_mapping, type_mapping, category_mapping):
    decoded_items = []
    for item in itemset:
        if item.startswith('brand_'):
            decoded_items.append(brand_mapping.get(int(item.replace('brand_', '')), 'Unknown Brand'))
        elif item.startswith('type_'):
            decoded_items.append(type_mapping.get(int(item.replace('type_', '')), 'Unknown Type'))
        elif item.startswith('category_'):
            decoded_items.append(category_mapping.get(int(item.replace('category_', '')), 'Unknown Category'))
        else:
            decoded_items.append(item)
    return decoded_items

# Tính các chỉ số
def calculate_additional_metrics(rules):
    if not rules.empty:
        rules['Lift'] = rules['lift']
        rules['Leverage'] = rules['leverage']
        rules['Conviction'] = rules['conviction']
    return rules

for col1, col2 in column_pairs:
    print(f"Đang xử lý với cặp cột: {col1} và {col2}")
    try:
        # Chuẩn bị dữ liệu
        grouped_data = df.groupby([col1, col2]).size().reset_index().drop(columns=0)
        grouped_data = grouped_data.apply(lambda x: '-'.join(x.astype(str)), axis=1).tolist()
        
        # Chuyển dữ liệu thành ma trận giao dịch
        te = TransactionEncoder()
        te_ary = te.fit(grouped_data).transform(grouped_data)
        df_transformed = pd.DataFrame(te_ary, columns=te.columns_)

        # Áp dụng FP-Growth
        min_support = 0.05  # Ngưỡng hỗ trợ
        frequent_itemsets = fpgrowth(df_transformed, min_support=min_support, use_colnames=True)
        if frequent_itemsets.empty:
            print(f"Không tìm thấy itemsets nào cho {col1} và {col2} với min_support = {min_support}")
            continue
        
        print(f"Frequent Itemsets:\n{frequent_itemsets}")

        # Áp dụng Association Rules
        min_lift = 1.0  # Ngưỡng lift
        rules = association_rules(frequent_itemsets, metric='lift', min_threshold=min_lift)
        rules = calculate_additional_metrics(rules)  # Tính các chỉ số bổ sung

        best_rules = select_best_rules(rules, metric='lift', n_best=1)
        
        if best_rules is None or best_rules.empty:
            print(f"Không tìm thấy rules nào tốt cho {col1} và {col2} với min_lift = {min_lift}")
        else:
            print(f"Best Rules for {col1} và {col2}:")
            for _, rule in best_rules.iterrows():
                antecedents, consequents = decode_itemset(rule['antecedents'], product_brand_mapping, product_type_mapping, product_category_mapping), decode_itemset(rule['consequents'], product_brand_mapping, product_type_mapping, product_category_mapping)
                print(f"  antecedents: {antecedents} => consequents: {consequents}")
                print(f"    Lift: {rule['Lift']:.2f}, Leverage: {rule['Leverage']:.4f}, Conviction: {rule['Conviction']:.2f}")

    except MemoryError as me:
        print(f"Lỗi bộ nhớ với cột {col1} và {col2}: {me}")
    except Exception as e:
        print(f"Lỗi xảy ra với cột {col1} và {col2}: {e}")

# In kết quả
print("Danh sách các luật tốt nhất:")
for result in results:
    print(f"\nCặp cột: {result['columns']}")
    print(result['best_rules'])
    
print("Xử lý hoàn tất!")
