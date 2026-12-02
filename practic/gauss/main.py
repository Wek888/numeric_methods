def print_augmented(A, b, title=""):
    """Печатает расширенную матрицу [A | b]."""
    if title:
        print(f"\n{title}")
    n = len(A)
    for i in range(n):
        row = " ".join(f"{A[i][j]:9.4f}" for j in range(n))
        print(f"[ {row} | {b[i]:9.4f} ]")


def gauss_solve(A, b, verbose=True, eps=1e-12):
    """
    Решает СЛАУ Ax = b методом Гаусса с частичным выбором ведущего элемента.
    Возвращает вектор решения x.
    """
    A = [row[:] for row in A]  # копия, чтобы не портить исходную матрицу
    b = b[:]
    n = len(A)

    if verbose:
        print_augmented(A, b, "Исходная расширенная матрица [A | b]")

    # — Прямой ход —————————————————————————————
    for k in range(n):
        # 1. Выбор ведущего элемента: ищем максимум по модулю в столбце k
        pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
        if abs(A[pivot][k]) < eps:
            raise ValueError("Матрица вырождена или близка к вырожденной")

        # 2. При необходимости меняем строки
        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            b[k], b[pivot] = b[pivot], b[k]
            if verbose:
                print(f"\nШаг {k+1}: меняем строки {k+1} и {pivot+1}")
                print_augmented(A, b)

        # 3. Исключаем элементы под диагональю в столбце k
        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            if abs(factor) < eps:
                continue
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print(f"\nШаг {k+1}: R{i+1} = R{i+1} – ({factor:.4f}) · R{k+1}")
                print_augmented(A, b)

    # — Обратный ход —————————————————————————————
    x = [0.0] * n
    if verbose:
        print("\nОбратная подстановка:")
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
        if verbose:
            print(f"x{i+1} = ({b[i]:.4f} - {s:.4f}) / {A[i][i]:.4f} = {x[i]:.4f}")
    return x


import numpy as np

# Задача 1

A1 = [
    [1, 2, 3, 4],
    [2, 3, 4, 1],
    [3, 4, 1, 2],
    [4, 1, 2, 3],]
    
b1 = [30, 25, 24, 27]

A1_np = np.array(A1, dtype=float)
b1_np = np.array(b1, dtype=float)

print("det A       =", np.linalg.det(A1_np))
print("rank(A)     =", np.linalg.matrix_rank(A1_np))
print("cond(A)     =", np.linalg.cond(A1_np))

Ab1_np = np.column_stack([A1_np, b1_np])
print("rank([A|b]) =", np.linalg.matrix_rank(Ab1_np))


def gauss_no_pivot(A, b, eps=1e-12):
    A = [row[:] for row in A]
    b = b[:]
    n = len(A)

    for k in range(n):
        if abs(A[k][k]) < eps:
            raise ValueError("Нулевой ведущий элемент ")

        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]

            for j in range(k, n):
                A[i][j] -= factor * A[k][j]

            b[i] -= factor * b[k]


    x = [0.0] * n

    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
    
    return x


x_no_pivot = gauss_no_pivot(A1, b1)
print("Решение без pivoting:", [round(v, 6) for v in x_no_pivot])

x_pivot = gauss_solve(A1, b1, verbose=True)
print("\nРешение (с pivoting):", [round(v, 6) for v in x_pivot])

x_np = np.linalg.solve(A1_np, b1_np)
print("NumPy:               ", x_np)

print("Совпадает (no pivot):", np.allclose(x_no_pivot, x_np))
print("Совпадает (pivot):   ", np.allclose(x_pivot, x_np))

for i in range(len(A1)):
    lhs = sum(A1[i][j] * x_pivot[j] for j in range(len(A1)))
    print(f"Уравнение {i+1}: {lhs:.10f}  (должно быть {b1[i]})")


