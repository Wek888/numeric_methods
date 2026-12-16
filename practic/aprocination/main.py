import numpy as np
import matplotlib.pyplot as plt

# — 1. Синтетические шумные данные ————————————————
# Истинная зависимость: y = 3x + 2.0, шум σ = 1.5, выброс в i = 15
rng = np.random.default_rng(0)
n = 30
x = rng.uniform(0, 10, n)
y_true = 3.0 * x + 2.0
y = y_true + rng.normal(0, 1.5, n)
y[14] = y[14] + 20.0

# — 2. МНК для линейной модели (вручную) ————————————————
def least_squares_linear(x, y):
    """
    Возвращает (a, b) для модели y = a*x + b по формулам нормальных уравнений.
    """
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    b = (sum_y - a * sum_x) / n
    return a, b

a_all, b_all = least_squares_linear(x, y)
print(f"МНК с выбросом: y = {a_all:.4f} x + {b_all:.4f}")

# — 3. Прогноз, остатки, метрики (с выбросом) ————————————————
y_pred_all = a_all * x + b_all
residuals_all = y - y_pred_all
ss_res_all = np.sum(residuals_all ** 2)
ss_tot_all = np.sum((y - y.mean()) ** 2)
r2_all = 1 - ss_res_all / ss_tot_all
rmse_all = np.sqrt(ss_res_all / n)

# — 4. МНК без выброса ————————————————
mask = np.ones(n, dtype=bool)
mask[14] = False
x_clean = x[mask]
y_clean = y[mask]

a_clean, b_clean = least_squares_linear(x_clean, y_clean)
print(f"МНК без выброса: y = {a_clean:.4f} x + {b_clean:.4f}")

y_pred_clean = a_clean * x_clean + b_clean
residuals_clean = y_clean - y_pred_clean
ss_res_clean = np.sum(residuals_clean ** 2)
ss_tot_clean = np.sum((y_clean - y_clean.mean()) ** 2)
r2_clean = 1 - ss_res_clean / ss_tot_clean
rmse_clean = np.sqrt(ss_res_clean / len(x_clean))

# — 5. Сводная таблица ————————————————
print(f"\n{'Случай':>15} | {'a':>8} | {'b':>8} | {'R^2':>8} | {'RMSE':>8}")
print("-" * 58)
print(f"{'С выбросом':>15} | {a_all:>8.4f} | {b_all:>8.4f} | {r2_all:>8.4f} | {rmse_all:>8.4f}")
print(f"{'Без выброса':>15} | {a_clean:>8.4f} | {b_clean:>8.4f} | {r2_clean:>8.4f} | {rmse_clean:>8.4f}")
print(f"{'Истина':>15} | {3.0:>8.4f} | {2.0:>8.4f} | {'—':>8} | {1.5:>8.4f}")

print(f"\nОстаток в точке выброса (с выбросом): {residuals_all[14]:.4f}")

# — 6. Графики остатков для обоих случаев ————————————————
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# левый: остатки с выбросом
axes[0].scatter(y_pred_all, residuals_all, alpha=0.6, color='crimson')
axes[0].axhline(0, color='black', lw=1, linestyle='--')
axes[0].set_xlabel('прогноз ý')
axes[0].set_ylabel('остаток у - ý')
axes[0].set_title('Остатки: с выбросом')
axes[0].grid(True, alpha=0.3)

# правый: остатки без выброса
axes[1].scatter(y_pred_clean, residuals_clean, alpha=0.6, color='steelblue')
axes[1].axhline(0, color='black', lw=1, linestyle='--')
axes[1].set_xlabel('прогноз ý')
axes[1].set_ylabel('остаток у - ý')
axes[1].set_title('Остатки: без выброса')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()