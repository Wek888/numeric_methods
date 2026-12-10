import numpy as np
import matplotlib.pyplot as plt

# — Линейная интерполяция ————————————————————————————————
def linear_interp(x_nodes, y_nodes, x):
    """
    Кусочно-линейная интерполяция.
    Ищет отрезок [x_i, x_{i+1}], содержащий x, и вычисляет у на прямой.
    """
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона [{x_nodes[0]}, {x_nodes[-1]}]")

# — Полином Лагранжа ————————————————————————————————
def lagrange(x_nodes, y_nodes, x):
    """
    Интерполяционный полином Лагранжа.
    Суммирует y_i * L_i(x), где L_i(x) = prod_{j != i} (x - x_j)/(x_i - x_j).
    """
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result

# — Данные: таблица значений e^x ————————————————
x_table = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y_table = np.array([1.0, 2.718, 7.389, 20.086, 54.598])
x_test = np.array([0.5, 1.5, 2.5, 3.5])

# — Восстановление промежуточных значений ————————————————
print(f"{'x':>4} | {'e^x':>12} | {'линейная':>12} | {'ошибка лин':>12} | {'Лагранж':>12} | {'ошибка Лагр':>12}")
print("-" * 84)

for x in x_test:
    true_value = np.exp(x)
    linear_value = linear_interp(x_table, y_table, x)
    lagrange_value = lagrange(x_table, y_table, x)
    linear_error = abs(linear_value - true_value)
    lagrange_error = abs(lagrange_value - true_value)

    print(
        f"{x:>4.1f} | {true_value:>12.6f} | {linear_value:>12.6f} | "
        f"{linear_error:>12.6e} | {lagrange_value:>12.6f} | {lagrange_error:>12.6e}"
    )

# — Визуализация ————————————————
x_dense = np.linspace(x_table[0], x_table[-1], 300)
y_true = np.exp(x_dense)
y_linear = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lagrange = np.array([lagrange(x_table, y_table, x) for x in x_dense])

plt.figure(figsize=(10, 6))
plt.plot(x_dense, y_true, 'k--', linewidth=1, label='e^x — эталон')
plt.plot(x_dense, y_linear, 'b-', linewidth=2, label='линейная интерполяция')
plt.plot(x_dense, y_lagrange, 'r-', linewidth=1.5, label='полином Лагранжа')
plt.plot(x_table, y_table, 'ko', markersize=8, label='узлы таблицы')
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Интерполяция табличных значений e^x')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.show()