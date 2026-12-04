#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <algorithm>

// Вычисление нормы бесконечность вектора
double norm_inf(const std::vector<double>& v) {
    double mx = 0.0;
    for (double val : v) {
        mx = std::max(mx, std::abs(val));
    }
    return mx;
}

// Умножение симметричной матрицы (хранится только нижний треугольник) на вектор: b = A * x
std::vector<double> matvec_symm(const std::vector<double>& A_packed, const std::vector<const double*>& row, const std::vector<double>& x, int n) {
    std::vector<double> b(n, 0.0);
    for (int i = 0; i < n; ++i) {
        b[i] += row[i][i] * x[i];
        for (int j = 0; j < i; ++j) {
            double val = row[i][j];
            b[i] += val * x[j];
            b[j] += val * x[i];
        }
    }
    return b;
}

// Решение СЛАУ методом LDL^T (In-Place факторизация нижнего треугольника)
std::vector<double> solve_ldlt(std::vector<double>& A_packed, std::vector<double*>& row, std::vector<double> b, int n, double& time_ms) {
    auto t1 = std::chrono::high_resolution_clock::now();

    // 1. Факторизация A = L * D * L^T (Алгоритм 5)
    std::vector<double> v(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            double sum = 0.0;
            const double* row_i = row[i];
            const double* row_j = row[j];
            for (int p = 0; p < j; ++p) {
                sum += row_i[p] * v[p];
            }
            v[j] = row_i[j] - sum;               // v_j = l_ij * d_j
            row[i][j] = v[j] / row[j][j];        // l_ij = v_j / d_j (сохраняем l_ij на место a_ij)
        }

        double sum_d = 0.0;
        const double* row_i = row[i];
        for (int p = 0; p < i; ++p) {
            sum_d += row_i[p] * v[p];
        }
        row[i][i] = row[i][i] - sum_d;           // d_i (сохраняем d_i на место a_ii)
    }

    // 2. Прямой ход: Решение L * y = b (L - унитреугольная с 1 на диагонали)
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) {
        double sum = b[i];
        const double* row_i = row[i];
        for (int j = 0; j < i; ++j) {
            sum -= row_i[j] * y[j];
        }
        y[i] = sum;
    }

    // 3. Диагональный шаг: Решение D * z = y
    std::vector<double> z(n);
    for (int i = 0; i < n; ++i) {
        z[i] = y[i] / row[i][i];
    }

    // 4. Обратный ход: Решение L^T * x = z
    std::vector<double> x = z;
    for (int i = n - 1; i >= 0; --i) {
        for (int j = i + 1; j < n; ++j) {
            x[i] -= row[j][i] * x[j];
        }
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    time_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return x;
}

// Метод Гаусса с выбором ведущего элемента (для сравнительного анализа)
std::vector<double> solve_gauss_pivot(std::vector<double> A_full, std::vector<double> b, int n, double& time_ms) {
    auto t1 = std::chrono::high_resolution_clock::now();

    std::vector<double*> A(n);
    for (int i = 0; i < n; ++i) {
        A[i] = &A_full[i * n];
    }

    for (int k = 0; k < n; ++k) {
        int max_row = k;
        double max_val = std::abs(A[k][k]);
        for (int i = k + 1; i < n; ++i) {
            double cur_val = std::abs(A[i][k]);
            if (cur_val > max_val) {
                max_val = cur_val;
                max_row = i;
            }
        }
        if (max_row != k) {
            std::swap(A[k], A[max_row]);
            std::swap(b[k], b[max_row]);
        }

        double pivot = A[k][k];
        for (int i = k + 1; i < n; ++i) {
            double factor = A[i][k] / pivot;
            double* row_i = A[i];
            const double* row_k = A[k];
            for (int j = k + 1; j < n; ++j) {
                row_i[j] -= factor * row_k[j];
            }
            b[i] -= factor * b[k];
        }
    }

    std::vector<double> x(n);
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        const double* row_i = A[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= row_i[j] * x[j];
        }
        x[i] = sum / row_i[i];
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    time_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return x;
}

void export_benchmark() {
    std::vector<int> sizes = {500, 1000, 1500, 2000};
    int m = 7;
    int k_group = 4;
    double eps = std::pow(10.0, -k_group);

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-100.0, 0.0);

    std::ofstream out("benchmark_ldlt.json");
    out << "[\n";

    for (size_t s = 0; s < sizes.size(); ++s) {
        int n = sizes[s];
        size_t total_elements = (size_t)n * (n + 1) / 2;
        std::vector<double> A_packed(total_elements);
        std::vector<double*> row(n);
        std::vector<const double*> row_const(n);

        size_t offset = 0;
        for (int i = 0; i < n; ++i) {
            row[i] = &A_packed[offset];
            row_const[i] = &A_packed[offset];
            offset += (i + 1);
        }

        // Заполнение матрицы A
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                row[i][j] = dist(rng);
            }
        }
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < i; ++j) sum += row[i][j];
            for (int j = i + 1; j < n; ++j) sum += row[j][i];
            row[i][i] = -sum + (i == 0 ? eps : 0.0);
        }

        std::vector<double> x_exact(n);
        for (int i = 0; i < n; ++i) x_exact[i] = m + i;

        std::vector<double> b = matvec_symm(A_packed, row_const, x_exact, n);

        // Полная матрица для обычного Гаусса
        std::vector<double> A_full(n * n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                A_full[i * n + j] = row[i][j];
                A_full[j * n + i] = row[i][j];
            }
        }

        double t_gauss = 0.0, t_ldlt = 0.0;
        solve_gauss_pivot(A_full, b, n, t_gauss);
        std::vector<double> A_packed_copy = A_packed;
        std::vector<double*> row_copy = row;
        solve_ldlt(A_packed_copy, row_copy, b, n, t_ldlt);

        out << "  {\n";
        out << "    \"n\": " << n << ",\n";
        out << "    \"time_gauss\": " << t_gauss << ",\n";
        out << "    \"time_ldlt\": " << t_ldlt << "\n";
        out << "  }" << (s + 1 == sizes.size() ? "\n" : ",\n");
    }
    out << "]\n";
}

int main(int argc, char** argv) {
    int n = 2000;
    int m = 7;          // Номер в списке группы
    int k_group = 4;    // Номер группы

    if (argc >= 2) n = std::stoi(argv[1]);
    if (argc >= 3) m = std::stoi(argv[2]);
    if (argc >= 4) k_group = std::stoi(argv[3]);

    double eps = std::pow(10.0, -k_group);

    // Память выделяется ТОЛЬКО под нижний треугольник: n*(n+1)/2 элементов
    size_t total_elements = (size_t)n * (n + 1) / 2;
    std::vector<double> A_packed(total_elements);
    std::vector<double*> row(n);
    std::vector<const double*> row_const(n);

    size_t offset = 0;
    for (int i = 0; i < n; ++i) {
        row[i] = &A_packed[offset];
        row_const[i] = &A_packed[offset];
        offset += (i + 1);
    }

    std::mt19937_64 rng(1337);
    std::uniform_real_distribution<double> dist(-100.0, 0.0);

    // Генерация строго недиагональных элементов a_ij (i > j)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            row[i][j] = dist(rng);
        }
    }

    // Вычисление главной диагонали:
    // a_ii = -sum_{j != i} a_ij для 2 <= i <= n
    // a_11 = -sum_{j != 1} a_1j + 10^(-k)
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < i; ++j) {
            sum += row[i][j];
        }
        for (int j = i + 1; j < n; ++j) {
            sum += row[j][i];
        }
        row[i][i] = -sum + (i == 0 ? eps : 0.0);
    }

    std::vector<double> x_exact(n);
    for (int i = 0; i < n; ++i) {
        x_exact[i] = m + i;
    }

    // Вектор b = A * x_exact
    std::vector<double> b = matvec_symm(A_packed, row_const, x_exact, n);

    // Подготовка полной матрицы для запуска метода Гаусса из Лаб 3
    std::vector<double> A_full(n * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            A_full[i * n + j] = row[i][j];
            A_full[j * n + i] = row[i][j];
        }
    }

    // 1. Метод Гаусса с выбором главного элемента (Лаб 3)
    double time_gauss = 0.0;
    std::vector<double> x_gauss = solve_gauss_pivot(A_full, b, n, time_gauss);

    // 2. Метод LDL^T (Лаб 4)
    std::vector<double> A_packed_ldlt = A_packed;
    std::vector<double*> row_ldlt = row;
    double time_ldlt = 0.0;
    std::vector<double> x_ldlt = solve_ldlt(A_packed_ldlt, row_ldlt, b, n, time_ldlt);

    // Вычисление невязки и погрешности для LDL^T
    std::vector<double> Ax_ldlt = matvec_symm(A_packed, row_const, x_ldlt, n);
    std::vector<double> r(n), err(n);
    for (int i = 0; i < n; ++i) {
        r[i] = Ax_ldlt[i] - b[i];
        err[i] = x_ldlt[i] - x_exact[i];
    }
    double res_norm = norm_inf(r);
    double rel_err = norm_inf(err) / norm_inf(x_exact);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "========================================================\n";
    std::cout << "Параметры: n = " << n << ", m = " << m << ", k = " << k_group << "\n";
    std::cout << "========================================================\n\n";

    std::cout << "РЕЗУЛЬТАТЫ МЕТОДА LDL^T:\n";
    std::cout << "1. Первые 5 координат вектора приближенного решения x*:\n   ";
    for (int i = 0; i < 5; ++i) std::cout << x_ldlt[i] << " ";
    std::cout << "\n\n";

    std::cout << "2. Норма вектора невязки ||r||_inf     : " << std::scientific << res_norm << "\n";
    std::cout << "3. Относительная погрешность           : " << rel_err << "\n";
    std::cout << std::fixed;
    std::cout << "4. Время выполнения LDL^T             : " << time_ldlt / 1000.0 << " c (" << time_ldlt << " мс)\n";
    std::cout << "   Время выполнения метода Гаусса (Лаб 3): " << time_gauss / 1000.0 << " c (" << time_gauss << " мс)\n";
    std::cout << "   Коэффициент ускорения (T_gauss/T_ldlt): " << std::setprecision(2) << (time_gauss / time_ldlt) << "x\n";
    std::cout << "========================================================\n";

    export_benchmark();
    return 0;
}