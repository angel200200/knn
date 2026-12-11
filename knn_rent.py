import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 讀取資料集
df = pd.read_csv('rent_data.csv')
X = df[['Area_Ping', 'Minutes_To_School']]
y = df['Monthly_Rent']

# 2. 切分訓練集與測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. 訓練 KNN Regression 模型 (K=3)
k = 3
model = KNeighborsRegressor(n_neighbors=k, weights='distance')
model.fit(X_train, y_train)

# 4. 評估模型誤差
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"=== KNN Regression (K={k}) 租金預測評估 ===")
print(f"平均絕對誤差 (MAE): {mae:.1f} 元")

# 5. 預測新看房情境：7.2 坪、距學校 5 分鐘
new_room = pd.DataFrame({'Area_Ping': [7.2], 'Minutes_To_School': [5]})
pred_rent = model.predict(new_room)[0]
print(f"預測【7.2 坪 + 距學校 5 分鐘】的合理月租金：{pred_rent:.0f} 元")

# 6. 繪製並儲存圖表
plt.figure(figsize=(8, 5))
plt.scatter(df['Area_Ping'], df['Monthly_Rent'], color='royalblue', label='實際租屋行情', s=65)
plt.scatter(7.2, pred_rent, color='crimson', marker='*', s=220, label=f'新看房預測 (7.2坪/5分鐘: {pred_rent:.0f}元)')
plt.title('KNN Regression 學生套房租金預測', fontsize=14)
plt.xlabel('房間坪數 (坪)', fontsize=12)
plt.ylabel('每月租金 (元)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('knn_rent_result.png', dpi=300)
plt.show()