import numpy as np
import matplotlib.pyplot as plt

# — 1. Таблица значений f(t) = sin(t) ————————————————
h = 0.1
t = np.arange(0.0, np.pi + h / 2, h)
f = np.sin(t)
f_prime_true = np.cos(t)

# — 2. Производная тремя схемами (вручную) ————————————————
def forward_diff(y, h):
    """Правая разность: (y[i+1] - y[i]) / h."""
    res = np.full_like(y, np.nan)
    res[:-1] = (y[1:] - y[:-1]) / h
    return res

def backward_diff(y, h):
    """Левая разность: (y[i] - y[i-1]) / h."""
    res = np.full_like(y, np.nan)
    res[1:] = (y[1:] - y[:-1]) / h
    return res

def central_diff(y, h):
    """Центральная разность: (y[i+1] - y[i-1]) / (2h)."""
    res = np.full_like(y, np.nan)
    res[1:-1] = (y[2:] - y[:-2]) / (2 * h)
    return res

f_fwd = forward_diff(f, h)
f_bwd = backward_diff(f, h)
f_cen = central_diff(f, h)

# — 3. Сравнение с эталоном cos(t) ————————————————
mask_fwd = ~np.isnan(f_fwd)
mask_bwd = ~np.isnan(f_bwd)
mask_cen = ~np.isnan(f_cen)

err_fwd = np.abs(f_fwd[mask_fwd] - f_prime_true[mask_fwd]).mean()
err_bwd = np.abs(f_bwd[mask_bwd] - f_prime_true[mask_bwd]).mean()
err_cen = np.abs(f_cen[mask_cen] - f_prime_true[mask_cen]).mean()

print("Схема          Средняя абсолютная ошибка   Порядок (теория)")
print(f"Правая         {err_fwd:.6f}                    O(h)")
print(f"Левая          {err_bwd:.6f}                    O(h)")
print(f"Центральная    {err_cen:.6f}                    O(h²)")

# — 4. Уменьшение шага в 2 раза ————————————————
h2 = 0.05
t2 = np.arange(0.0, np.pi + h2 / 2, h2)
f2 = np.sin(t2)
f2_true = np.cos(t2)

f2_fwd = forward_diff(f2, h2)
f2_bwd = backward_diff(f2, h2)
f2_cen = central_diff(f2, h2)

err2_fwd = np.abs(f2_fwd[~np.isnan(f2_fwd)] - f2_true[~np.isnan(f2_fwd)]).mean()
err2_bwd = np.abs(f2_bwd[~np.isnan(f2_bwd)] - f2_true[~np.isnan(f2_bwd)]).mean()
err2_cen = np.abs(f2_cen[~np.isnan(f2_cen)] - f2_true[~np.isnan(f2_cen)]).mean()

print("\nПри h = 0.05:")
print(f"Правая:      {err2_fwd:.6f}  (уменьшилась в {err_fwd / err2_fwd:.2f} раз)")
print(f"Левая:       {err2_bwd:.6f}  (уменьшилась в {err_bwd / err2_bwd:.2f} раз)")
print(f"Центральная: {err2_cen:.6f}  (уменьшилась в {err_cen / err2_cen:.2f} раз)")

# — 5. Ошибка vs h в log-log ————————————————
h_values = [0.2, 0.1, 0.05, 0.025]
errors_fwd = []
errors_bwd = []
errors_cen = []

for hh in h_values:
    tt = np.arange(0.0, np.pi + hh / 2, hh)
    ff = np.sin(tt)
    ff_true = np.cos(tt)

    d_fwd = forward_diff(ff, hh)
    d_bwd = backward_diff(ff, hh)
    d_cen = central_diff(ff, hh)

    errors_fwd.append(np.abs(d_fwd[~np.isnan(d_fwd)] - ff_true[~np.isnan(d_fwd)]).mean())
    errors_bwd.append(np.abs(d_bwd[~np.isnan(d_bwd)] - ff_true[~np.isnan(d_bwd)]).mean())
    errors_cen.append(np.abs(d_cen[~np.isnan(d_cen)] - ff_true[~np.isnan(d_cen)]).mean())

log_h = np.log(h_values)
slope_fwd = np.polyfit(log_h, np.log(errors_fwd), 1)[0]
slope_bwd = np.polyfit(log_h, np.log(errors_bwd), 1)[0]
slope_cen = np.polyfit(log_h, np.log(errors_cen), 1)[0]

print("\nНаклоны в log-log (оценка порядка ошибки):")
print(f"Правая:      {slope_fwd:.3f}  (теория: 1)")
print(f"Левая:       {slope_bwd:.3f}  (теория: 1)")
print(f"Центральная: {slope_cen:.3f}  (теория: 2)")

plt.figure(figsize=(8, 5))
plt.loglog(h_values, errors_fwd, 'g^-', label='правая разность')
plt.loglog(h_values, errors_bwd, 'bv-', label='левая разность')
plt.loglog(h_values, errors_cen, 'ro-', label='центральная разность')
plt.xlabel('h')
plt.ylabel('средняя абсолютная ошибка')
plt.title('Ошибка дифференцирования vs шаг h')
plt.grid(True, which='both', alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

print("\nВывод:")
print("Центральная разность точнее односторонних примерно на порядок при малых h.")
print("Правая и левая разности дают ошибку O(h): при уменьшении h в 2 раза ошибка падает примерно вдвое.")
print("Центральная разность даёт ошибку O(h²): при уменьшении h в 2 раза ошибка падает примерно вчетверо.")
print("Это согласуется с теорией: в центральной разности член с f'' сокращается, остаётся O(h²).")