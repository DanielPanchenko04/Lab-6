import os
import time
import matplotlib.pyplot as plt
import numpy as np

# Імпортуємо наші функції з інших файлів
from generators import generate_polygon, visualize_polygon
from algorithms import gauss_area, monte_carlo_area


def main():
    # Налаштовуємо шляхи до папки images, щоб картинки зберігалися правильно
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    images_dir = os.path.join(base_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)

    print("=== Експеримент 1: Генерація та візуалізація полігонів ===")
    poly_10 = generate_polygon(10, radius=10)
    poly_50 = generate_polygon(50, radius=10)
    poly_100 = generate_polygon(100, radius=10)

    # Зберігаємо візуалізацію одного з полігонів для звіту
    poly_10_path = os.path.join(images_dir, 'polygon_10.png')
    poly_50_path = os.path.join(images_dir, 'polygon_50.png')
    poly_100_path = os.path.join(images_dir, 'polygon_100.png')
    visualize_polygon(poly_10, filename=poly_10_path)
    visualize_polygon(poly_50, filename=poly_50_path)
    visualize_polygon(poly_100, filename=poly_100_path)
    print("Полігони згенеровано. Приклад збережено в папку images/\n")

    print("=== Експеримент 2: Дослідження точності Монте-Карло (N=50) ===")
    m_values = [100, 1000, 10000, 100000]
    errors = []
    shapely_area_50 = poly_50.area

    for m in m_values:
        mc_area = monte_carlo_area(poly_50, m)
        # Рахуємо відносну похибку у відсотках
        error = abs(mc_area - shapely_area_50) / shapely_area_50 * 100
        errors.append(error)
        print(
            f"Точок (M) = {m:<7} | Площа MC: {mc_area:<8.2f} | Еталон: {shapely_area_50:<8.2f} | Похибка: {error:.2f}%")

    # Будуємо та зберігаємо графік похибки
    plt.figure(figsize=(8, 5))
    plt.plot(m_values, errors, marker='o', linestyle='-', color='red', linewidth=2)
    plt.xscale('log')  # Логарифмічна шкала для осі X (щоб точки не зливалися)
    plt.xlabel('Кількість точок (M)')
    plt.ylabel('Відносна похибка (%)')
    plt.title('Залежність похибки Монте-Карло від кількості точок')
    plt.grid(True, linestyle='--', alpha=0.7)

    error_plot_path = os.path.join(images_dir, 'error_plot.png')
    plt.savefig(error_plot_path)
    plt.close()
    print("Графік похибки збережено як error_plot.png\n")

    print("=== Експеримент 3: Аналіз продуктивності (Benchmark) ===")
    n_values = [10, 50, 100, 1000]
    M_BENCHMARK = 100000

    print(f"{'Вершин (N)':<12} | {'Shapely (с)':<15} | {'Гаус (с)':<15} | {'Монте-Карло (с)':<15}")
    print("-" * 65)

    # Списки для збереження часу, щоб потім побудувати графік
    times_shapely = []
    times_gauss = []
    times_mc = []

    for n in n_values:
        poly = generate_polygon(n, radius=20)

        # 1. Заміряємо Shapely
        start = time.perf_counter()
        _ = poly.area
        t_shapely = time.perf_counter() - start
        times_shapely.append(t_shapely)

        # 2. Заміряємо Гауса
        start = time.perf_counter()
        _ = gauss_area(poly)
        t_gauss = time.perf_counter() - start
        times_gauss.append(t_gauss)

        # 3. Заміряємо Монте-Карло
        start = time.perf_counter()
        _ = monte_carlo_area(poly, M_BENCHMARK)
        t_mc = time.perf_counter() - start
        times_mc.append(t_mc)

        print(f"{n:<12} | {t_shapely:<15.6f} | {t_gauss:<15.6f} | {t_mc:<15.6f}")

    # --- Будуємо графік швидкодії ---
    plt.figure(figsize=(8, 5))
    plt.plot(n_values, times_shapely, marker='o', label='Shapely (C++)')
    plt.plot(n_values, times_gauss, marker='s', label='Гаус (Аналітичний)')
    plt.plot(n_values, times_mc, marker='^', label='Монте-Карло (Імовірнісний)')

    plt.xscale('log')  # Логарифмічна шкала для N
    plt.yscale('log')  # Логарифмічна шкала для часу (бо різниця в тисячі разів)
    plt.xlabel('Кількість вершин (N)')
    plt.ylabel('Час виконання (секунди)')
    plt.title('Порівняння швидкодії алгоритмів')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    benchmark_plot_path = os.path.join(images_dir, 'time_benchmark.png')
    plt.savefig(benchmark_plot_path)
    plt.close()
    print("\nГрафік швидкодії збережено як time_benchmark.png\n")


if __name__ == "__main__":
    np.random.seed(42)  # Фіксуємо генератор випадкових чисел для стабільності результатів
    main()