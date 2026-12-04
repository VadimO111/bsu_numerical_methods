import json
import matplotlib.pyplot as plt

with open("benchmark_ldlt.json", "r") as f:
    data = json.load(f)

n_vals = [item["n"] for item in data]
t_gauss = [item["time_gauss"] / 1000.0 for item in data]
t_ldlt = [item["time_ldlt"] / 1000.0 for item in data]
speedup = [g / l for g, l in zip(t_gauss, t_ldlt)]

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(n_vals, t_gauss, "ro-", label="Метод Гаусса (Лаб 3)", linewidth=2)
plt.plot(n_vals, t_ldlt, "bs-", label="Метод LDL^T (Лаб 4)", linewidth=2)
plt.title("Сравнение времени решения")
plt.xlabel("Порядок матрицы N")
plt.ylabel("Время (секунды)")
plt.grid(True, which="both", ls=":")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(n_vals, speedup, "go-", label="Ускорение T_gauss / T_ldlt", linewidth=2)
plt.axhline(2.0, color="red", linestyle="--", alpha=0.7, label="Теоретический предел 2.0x")
plt.title("Коэффициент ускорения LDL^T относительно Гаусса")
plt.xlabel("Порядок матрицы N")
plt.ylabel("Кратность ускорения")
plt.ylim(1.0, 2.5)
plt.grid(True, which="both", ls=":")
plt.legend()

plt.tight_layout()
plt.savefig("ldlt_vs_gauss_comparison.png", dpi=300)
print("График сохранен: ldlt_vs_gauss_comparison.png")