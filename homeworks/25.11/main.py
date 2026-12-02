import math
import matplotlib.pyplot as plt


def bisection(f, a, b, eps=1e-9, max_iter=200):
    """
    Метод половинного деления с журналом итераций.
    Возвращает: (корень, журнал, статус)
    статус = 'ok'      – достигнута точность по длине интервала
    статус = 'f_zero'  – f(c) == 0 (точное попадание)
    статус = 'max_iter'– исчерпан лимит итераций
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(
            f"Нет смены знака на [{a}, {b}]: f(a)={fa}, f(b)={fb}"
        )
    journal = []  # список словарей – каждая запись = одна итерация
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a
        # записываем всё, что нужно для аудита
        journal.append({
            "iter": k,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "length": length,
        })
        # условия остановки
        if fc == 0:
            return c, journal, "f_zero"
        if length < eps:
            return c, journal, "ok"
        # обновляем интервал
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    return c, journal, "max_iter"


def print_journal(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | "
          f"{'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    for row in journal:
        print(f"{row['iter']:>3} | {row['a']:>12.6f} | {row['b']:>12.6f} | "
              f"{row['c']:>12.6f} | {row['f(c)']:>14.3e} | "
              f"{row['length']:>10.2e}")


def f1(x):
    return x**3 - 2*x - 5

print("ЗАДАЧА 1. f(x) = x^3 - 2x - 5 на [2, 3]")
print(f"f(2) = {f1(2)}")
print(f"f(3) = {f1(3)}")
print("Знак меняется: f(2) < 0 < f(3), корень на [2, 3] есть.")

root1, j1, s1 = bisection(f1, 2, 3, eps=1e-6)
print_journal(j1, "f(x) = x^3 - 2x - 5, [2, 3], eps=1e-6")
print(f"\nкорень: {root1:.9f}")
print(f"f(root) = {f1(root1):.3e}")
print(f"статус: {s1}, итераций: {len(j1)}")

first_small = None
for row in j1:
    if row["length"] < 1e-6:
        first_small = row["iter"]
        break
print(f"Длина впервые стала < 1e-6 на итерации: {first_small}")
print(f"Теоретическая оценка log2(1/1e-6) = {math.log2(1/1e-6):.3f} "
      f"→ округляя вверх: {math.ceil(math.log2(1/1e-6))}")


def f2(x):
    return x**3 - 4*x

print("ЗАДАЧА 2. f(x) = x^3 - 4x на [-3, 3]")

xs = [-3 + 0.5*i for i in range(13)]
print("x     | f(x)")
print("-" * 25)
for x in xs:
    print(f"{x:>5.1f} | {f2(x):>8.3f}")

print("\nПроверка целых точек:")
for x in [-3, -2, -1, 0, 1, 2, 3]:
    print(f"f({x:>2}) = {f2(x):>4.0f}")

intervals = [(-3, -1), (-1, 1), (1, 3)]
analytic = [-2, 0, 2]

print("\nИнтервал | корень (числ.) | корень (аналит.) | |Δ| | итераций")
print("-" * 75)
for (a, b), xa in zip(intervals, analytic):
    root, journal, status = bisection(f2, a, b, eps=1e-8)
    delta = abs(root - xa)
    print(f"[{a:>2}, {b:>2}] | {root:>14.9f} | {xa:>15} | "
          f"{delta:.3e} | {len(journal)}")

print("\nБисекция на всём [-3, 3] без локализации:")
root_all, j_all, s_all = bisection(f2, -3, 3, eps=1e-8)
print(f"найден корень: {root_all:.9f}, f = {f2(root_all):.3e}, "
      f"статус: {s_all}, итераций: {len(j_all)}")

plt.figure(figsize=(8, 4))
plt.axhline(0, color="black", linewidth=0.8)
plt.axvline(0, color="black", linewidth=0.8)
plt.plot(xs, [f2(x) for x in xs], marker="o", label="f(x) = x^3 - 4x")
plt.title("Задача 2: f(x) = x^3 - 4x на [-3, 3]")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
plt.close()
