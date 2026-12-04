import json
import matplotlib.pyplot as plt

with open("benchmark_ldlt.json", "r") as f:
    data = json.load(f)

n_vals = [item["n"] for item in data]
t_gauss = [item["time_gauss"] / 1000.0 for item in data]
t_ldlt = [item["time_ldlt"] / 1000.0 for item in data]
speedup = [g / l for g, l in zip(t_gauss, t_ldlt)]

plt.figure(figsize=(13, 5))

# 1. График времени
plt.subplot(1, 2, 1)
plt.plot(n_vals, t_gauss, "ro-", label="Метод Гаусса (Лаб 3)", linewidth=2.5)
plt.plot(n_vals, t_ldlt, "bs-", label="Метод LDL^T (Лаб 4)", linewidth=2.5)

for n, tg, tl in zip(n_vals, t_gauss, t_ldlt):
    plt.annotate(
        f"{tg:.2f}с",
        (n, tg),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        fontsize=9,
        color="red",
    )
    plt.annotate(
        f"{tl:.2f}с",
        (n, tl),
        textcoords="offset points",
        xytext=(0, -13),
        ha="center",
        fontsize=9,
        color="blue",
    )

plt.title("Сравнение времени решения (N=2000)", fontsize=13, fontweight="bold")
plt.xlabel("Порядок матрицы N", fontsize=11)
plt.ylabel("Время (секунды)", fontsize=11)
plt.grid(True, which="both", ls=":", alpha=0.6)
plt.legend(fontsize=10)

# 2. График ускорения
plt.subplot(1, 2, 2)
plt.plot(
    n_vals,
    speedup,
    "go-",
    label="Реальное ускорение (T_gauss / T_ldlt)",
    linewidth=2.5,
)
plt.axhline(
    2.0,
    color="red",
    linestyle="--",
    alpha=0.8,
    label="Теоретический минимум операций (2.0x)",
)

for n, s in zip(n_vals, speedup):
    plt.annotate(
        f"{s:.1f}x",
        (n, s),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        fontweight="bold",
        fontsize=10,
        color="green",
    )

plt.title(
    "Коэффициент ускорения LDL^T относительно Гаусса",
    fontsize=13,
    fontweight="bold",
)
plt.xlabel("Порядок матрицы N", fontsize=11)
plt.ylabel("Кратность ускорения (раз)", fontsize=11)
plt.ylim(bottom=1.0, top=max(speedup) * 1.25)  # Автоматический красивый масштаб
plt.grid(True, which="both", ls=":", alpha=0.6)
plt.legend(fontsize=10)

plt.tight_layout()
plt.savefig("ldlt_vs_gauss_comparison.png", dpi=300)
print("График обновлен: ldlt_vs_gauss_comparison.png")