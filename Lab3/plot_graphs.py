import json
import matplotlib.pyplot as plt

with open("benchmark_data.json", "r") as f:
    data = json.load(f)

n_vals = [item["n"] for item in data]
t_naive = [item["time_naive"] / 1000.0 for item in data]
t_pivot = [item["time_pivot"] / 1000.0 for item in data]
err_naive = [item["err_naive"] for item in data]
err_pivot = [item["err_pivot"] for item in data]
res_naive = [item["res_naive"] for item in data]
res_pivot = [item["res_pivot"] for item in data]

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(n_vals, err_naive, "ro-", label="Без выбора (naive)", linewidth=2)
plt.plot(n_vals, err_pivot, "bs-", label="С выбором по столбцу (pivot)", linewidth=2)
plt.yscale("log")
plt.title("Относительная погрешность ||x* - x|| / ||x||")
plt.xlabel("Порядок матрицы N")
plt.ylabel("Погрешность (log scale)")
plt.grid(True, which="both", ls=":")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(n_vals, t_naive, "ro-", label="Без выбора (naive)", linewidth=2)
plt.plot(n_vals, t_pivot, "bs-", label="С выбором по столбцу (pivot)", linewidth=2)
plt.title("Время работы алгоритмов")
plt.xlabel("Порядок матрицы N")
plt.ylabel("Время (секунды)")
plt.grid(True, which="both", ls=":")
plt.legend()

plt.tight_layout()
plt.savefig("gauss_comparison.png", dpi=300)
print("График сохранен: gauss_comparison.png")