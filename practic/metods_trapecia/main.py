import numpy as np

def rect_left(y, h):
    """Левые прямоугольники: h * sum(y[:-1])."""
    return h * np.sum(y[:-1])


def rect_right(y, h):
    """Правые прямоугольники: h * sum(y[1:])."""
    return h * np.sum(y[1:])


def rect_middle(y, h):
    """
    Средние прямоугольники.
    Для табличных данных без истинной функции приближаем f(x_i + h/2) как (y[i]+y[i+1])/2.
    Это эквивалентно трапециям — упрощённый вариант.
    """
    mids = 0.5 * (y[:-1] + y[1:])
    return h * np.sum(mids)


def trapezoid(y, h):
    """Метод трапеций."""
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])


def compute_errors(f, exact, h):
    x = np.arange(0.0, 2.0 + h / 2, h)
    y = f(x)
    return {
        "левые": abs(rect_left(y, h) - exact),
        "правые": abs(rect_right(y, h) - exact),
        "средние": abs(rect_middle(y, h) - exact),
        "трапеции": abs(trapezoid(y, h) - exact),
    }


functions = [
    ("x", lambda x: x, 2.0),
    ("x^2", lambda x: x ** 2, 8.0 / 3.0),
    ("e^x", lambda x: np.exp(x), np.exp(2.0) - 1.0),
]

h1 = 0.1
h2 = 0.05

print("Ошибки при h = 0.1:")
print(f"{'Функция':<8} | {'левые':>10} | {'правые':>10} | {'средние':>10} | {'трапеции':>10}")
print("-" * 62)
errors_h1 = {}
for name, f, exact in functions:
    errs = compute_errors(f, exact, h1)
    errors_h1[name] = errs
    print(f"{name:<8} | {errs['левые']:>10.6f} | {errs['правые']:>10.6f} | "
          f"{errs['средние']:>10.6f} | {errs['трапеции']:>10.6f}")

print("\nОшибки при h = 0.05:")
print(f"{'Функция':<8} | {'левые':>10} | {'правые':>10} | {'средние':>10} | {'трапеции':>10}")
print("-" * 62)
errors_h2 = {}
for name, f, exact in functions:
    errs = compute_errors(f, exact, h2)
    errors_h2[name] = errs
    print(f"{name:<8} | {errs['левые']:>10.6f} | {errs['правые']:>10.6f} | "
          f"{errs['средние']:>10.6f} | {errs['трапеции']:>10.6f}")

print("\nВо сколько раз уменьшилась ошибка при h: 0.1 -> 0.05:")
print(f"{'Функция':<8} | {'левые':>10} | {'правые':>10} | {'средние':>10} | {'трапеции':>10}")
print("-" * 62)
for name, f, exact in functions:
    e1 = errors_h1[name]
    e2 = errors_h2[name]
    def ratio(a, b):
        return a / b if b != 0 else float("inf")
    print(f"{name:<8} | {ratio(e1['левые'], e2['левые']):>10.3f} | "
          f"{ratio(e1['правые'], e2['правые']):>10.3f} | "
          f"{ratio(e1['средние'], e2['средние']):>10.3f} | "
          f"{ratio(e1['трапеции'], e2['трапеции']):>10.3f}")

print("\nВывод:")
print("На линейной функции x все методы точны, кроме левых и правых прямоугольников: у них ошибка O(h) и уменьшается примерно вдвое.")
print("На x^2 и e^x видно преимущество средних прямоугольников и трапеций: их ошибка O(h^2) и при уменьшении h вдвое падает примерно вчетверо.")
print("Левые и правые прямоугольники дают ошибку O(h): при уменьшении h вдвое ошибка уменьшается примерно в 2 раза.")
print("В документе средние прямоугольники для табличных данных приближены через среднее соседних узлов, поэтому здесь они совпадают с трапециями.")