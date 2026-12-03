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