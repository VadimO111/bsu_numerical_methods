#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <algorithm>

struct Result {
    std::vector<double> x;
    double residual_norm;
    double relative_error;
    double time_ms;
};

std::vector<double> matvec(const std::vector<double>& A, const std::vector<double>& x, int n) {
    std::vector<double> b(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        const double* row = &A[i * n];
        for (int j = 0; j < n; ++j) {
            sum += row[j] * x[j];
        }
        b[i] = sum;
    }
    return b;
}

double norm_inf(const std::vector<double>& v) {
    double mx = 0.0;
    for (double val : v) {
        mx = std::max(mx, std::abs(val));
    }
    return mx;
}

Result solve_gauss_naive(std::vector<double> A, std::vector<double> b, int n, const std::vector<double>& x_exact, const std::vector<double>& A_orig, const std::vector<double>& b_orig) {
    auto t1 = std::chrono::high_resolution_clock::now();

    for (int k = 0; k < n; ++k) {
        double pivot = A[k * n + k];
        if (std::abs(pivot) < 1e-15) {
            pivot = 1e-15;
        }
        for (int i = k + 1; i < n; ++i) {
            double factor = A[i * n + k] / pivot;
            for (int j = k + 1; j < n; ++j) {
                A[i * n + j] -= factor * A[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }

    std::vector<double> x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= A[i * n + j] * x[j];
        }
        x[i] = sum / A[i * n + i];
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    double time_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    std::vector<double> Ax = matvec(A_orig, x, n);
    std::vector<double> r(n), err(n);
    for (int i = 0; i < n; ++i) {
        r[i] = Ax[i] - b_orig[i];
        err[i] = x[i] - x_exact[i];
    }

    double res_norm = norm_inf(r);
    double rel_err = norm_inf(err) / norm_inf(x_exact);

    return {x, res_norm, rel_err, time_ms};
}

Result solve_gauss_pivot(std::vector<double> A_data, std::vector<double> b, int n, const std::vector<double>& x_exact, const std::vector<double>& A_orig, const std::vector<double>& b_orig) {
    auto t1 = std::chrono::high_resolution_clock::now();

    std::vector<double*> A(n);
    for (int i = 0; i < n; ++i) {
        A[i] = &A_data[i * n];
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

    std::vector<double> x(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        const double* row_i = A[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= row_i[j] * x[j];
        }
        x[i] = sum / row_i[i];
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    double time_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    std::vector<double> Ax = matvec(A_orig, x, n);
    std::vector<double> r(n), err(n);
    for (int i = 0; i < n; ++i) {
        r[i] = Ax[i] - b_orig[i];
        err[i] = x[i] - x_exact[i];
    }

    double res_norm = norm_inf(r);
    double rel_err = norm_inf(err) / norm_inf(x_exact);

    return {x, res_norm, rel_err, time_ms};
}

void run_benchmark_export() {
    std::vector<int> sizes = {200, 500, 1000, 1500, 2000};
    int m = 7;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-100.0, 100.0);

    std::ofstream out("benchmark_data.json");
    out << "[\n";

    for (size_t s = 0; s < sizes.size(); ++s) {
        int n = sizes[s];
        std::vector<double> A(n * n);
        for (int i = 0; i < n * n; ++i) A[i] = dist(rng);
        std::vector<double> x_exact(n);
        for (int i = 0; i < n; ++i) x_exact[i] = m + i;
        std::vector<double> b = matvec(A, x_exact, n);

        Result r_naive = solve_gauss_naive(A, b, n, x_exact, A, b);
        Result r_pivot = solve_gauss_pivot(A, b, n, x_exact, A, b);

        out << "  {\n";
        out << "    \"n\": " << n << ",\n";
        out << "    \"time_naive\": " << r_naive.time_ms << ",\n";
        out << "    \"time_pivot\": " << r_pivot.time_ms << ",\n";
        out << "    \"res_naive\": " << r_naive.residual_norm << ",\n";
        out << "    \"res_pivot\": " << r_pivot.residual_norm << ",\n";
        out << "    \"err_naive\": " << r_naive.relative_error << ",\n";
        out << "    \"err_pivot\": " << r_pivot.relative_error << "\n";
        out << "  }" << (s + 1 == sizes.size() ? "\n" : ",\n");
    }
    out << "]\n";
}

int main(int argc, char** argv) {
    int n = 2000;
    int m = 7;

    if (argc >= 2) n = std::stoi(argv[1]);
    if (argc >= 3) m = std::stoi(argv[2]);

    std::mt19937_64 rng(1337);
    std::uniform_real_distribution<double> dist(-100.0, 100.0);

    std::vector<double> A(n * n);
    for (int i = 0; i < n * n; ++i) {
        A[i] = dist(rng);
    }

    std::vector<double> x_exact(n);
    for (int i = 0; i < n; ++i) {
        x_exact[i] = m + i;
    }

    std::vector<double> b = matvec(A, x_exact, n);

    Result res_naive = solve_gauss_naive(A, b, n, x_exact, A, b);
    Result res_pivot = solve_gauss_pivot(A, b, n, x_exact, A, b);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "========================================================\n";
    std::cout << "Параметры: n = " << n << ", m = " << m << "\n";
    std::cout << "========================================================\n\n";

    std::cout << "1. Метод Гаусса БЕЗ выбора ведущего элемента:\n";
    std::cout << "Первые 5 компонент x*: ";
    for (int i = 0; i < 5; ++i) std::cout << res_naive.x[i] << " ";
    std::cout << "\n";
    std::cout << "Норма вектора невязки ||r||_inf : " << std::scientific << res_naive.residual_norm << "\n";
    std::cout << "Относительная погрешность       : " << res_naive.relative_error << "\n";
    std::cout << std::fixed << "Время выполнения                : " << res_naive.time_ms / 1000.0 << " c (" << res_naive.time_ms << " мс)\n\n";

    std::cout << "2. Метод Гаусса С ВЫБОРОМ ведущего элемента по столбцу:\n";
    std::cout << "Первые 5 компонент x*: ";
    for (int i = 0; i < 5; ++i) std::cout << res_pivot.x[i] << " ";
    std::cout << "\n";
    std::cout << "Норма вектора невязки ||r||_inf : " << std::scientific << res_pivot.residual_norm << "\n";
    std::cout << "Относительная погрешность       : " << res_pivot.relative_error << "\n";
    std::cout << std::fixed << "Время выполнения                : " << res_pivot.time_ms / 1000.0 << " c (" << res_pivot.time_ms << " мс)\n";
    std::cout << "========================================================\n";

    run_benchmark_export();
    return 0;
}