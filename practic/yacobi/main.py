import numpy as np
import matplotlib.pyplot as plt

def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000, verbose=False):
    """
    Метод Якоби для решения Ax = b.
    
    Возвращает: (x, journal, status)
    x       – найденное приближение
    journal – список записей {iter, residual, step}
    status  – 'ok' | 'max_iter' | 'diverged'
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    
    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.array(x0, dtype=float)
    
    diag = np.diag(A)
    if np.any(np.abs(diag) < 1e-15):
        raise ValueError("На диагонали есть нули – метод Якоби неприменим")
    
    journal = []
    prev_residual = None
    
    for k in range(1, max_iter + 1):
        # — Итерация Якоби ________________________________
        x_new = (b - A @ x + diag * x) / diag
        
        # — Контрольные величины ________________________________
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        
        journal.append({
            "iter": k,
            "residual": residual,
            "step": step,
        })
        
        if verbose:
            print(f"iter {k:3d}: residual = {residual:.3e}, "
                  f"step = {step:.3e}")
        
        # — Проверка расходимости ________________________________
        if prev_residual is not None and residual > 1e6 * prev_residual:
            return x_new, journal, "diverged"
        prev_residual = residual
        
        # — Условия остановки ________________________________
        if step < eps or residual < eps:
            return x_new, journal, "ok"
        
        x = x_new
    
    return x, journal, "max_iter"

def plot_convergence(journal, x_exact=None, A=None, b=None):
    """Строит графики невязки и шага по итерациям."""
    iters = [r["iter"] for r in journal]
    residuals = [r["residual"] for r in journal]
    steps = [r["step"] for r in journal]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    axes[0].semilogy(iters, residuals, 'o-', color='steelblue', lw=2)
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel(r"$|Ax^{k}|) - b$")
    axes[0].set_title("Невязка")
    axes[0].grid(True, alpha=0.3)
    
    axes[1].semilogy(iters, steps, 's-', color='crimson', lw=2)
    axes[1].set_xlabel("Итерация")
    axes[1].set_ylabel(r"$|x^{k}|) - x^{k}$")
    axes[1].set_title("Шаг")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# Задача 1 три системы 3*3 с одной правой частью
b1 = np.array([6, 25, -11], dtype=float)

A1 = np.array([
    [10, -1,  2],
    [ -1, 11, -1],
    [  2, -1, 10],
], dtype=float)

A2 = np.array([
    [ 5, -1,  2],
    [-1,  6, -1],
    [ 2, -1,  5],
], dtype=float)

A3 = np.array([
    [ 3, -1,  2],
    [-1,  4, -1],
    [ 2, -1,  3],
], dtype=float)
 
systems = [("A1", A1), ("A2", A2), ("A3", A3)]

print("Задача 1. Проверка диагонального преобладания и запуск Якоби")
print()

results = []
journals = {}

for name, A in systems:
    print(f"Матрица {name}:")
    print(A)
    print("Проверка диагонального преобладания:")

    for i in range(len(A)):
        diag = abs(A[i, i])
        off = np.sum(np.abs(A[i])) - diag
        
        print(f" строка {i+1}: |{A[i, i]:+.1f}| = {diag:.1f}, "
              f"сумма остальных = {off:.1f}, "
              f"{'OK' if diag > off else 'ПЛОХО'}")
    
    x, journal, status = jacobi(A, b1, eps=1e-10, max_iter=1000)
    journals[name] = journal

    print(f"Статус: {status}")
    print(f"Итераций: {len(journal)}")
    print(f"Решение: {np.round(x, 10)}")
    print(f"Невязка: {np.linalg.norm(A @ x - b1):.3e}")
    
    D = np.diag(np.diag(A))
    B_J = np.eye(len(A)) - np.linalg.solve(D, A)
    eigenvalues = np.linalg.eigvals(B_J)
    rho = np.max(np.abs(eigenvalues))

    print(f"Спектральный радиус rho(B_J) = {rho:.6f}")
    
    k_theory = np.log(1e-10) / np.log(rho)
    print(f"Теоретическая оценка итераций: {k_theory:.1f}")
    print()
    
    results.append((name, rho, len(journal), k_theory))

print("Сводная таблица:")
print(f"{'Матрица':<8} {'rho(B_J)':<12} {'Итераций':<10} {'Теория':<10}")

for name, rho, iters, k_theory in results:
    print(f"{name:<8} {rho:<12.6f} {iters:<10} {k_theory:<10.1f}")

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['steelblue', 'crimson', 'seagreen']

for (name, journal), color in zip(journals.items(), colors):
    iters = [r["iter"] for r in journal]
    residuals = [r["residual"] for r in journal]
    ax.semilogy(iters, residuals, 'o-', color=color, lw=2, label=name)


ax.set_xlabel("Итерация")
ax.set_ylabel(r"$|Ax^{(k)} - b|$")
ax.set_title("Невязка для трёх систем с разной степенью доминирования")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()