import numpy as np
from shapely.geometry import Point, Polygon


def gauss_area(polygon: Polygon) -> float:
    """
    Обчислює площу полігону за методом Гауса (Shoelace formula).
    """
    # Отримуємо координати вершин полігону
    x, y = polygon.exterior.coords.xy
    x = list(x)
    y = list(y)

    n = len(x) - 1  # Остання точка збігається з першою, тому -1
    area = 0.0

    # Формула Гауса
    for i in range(n):
        area += (x[i] * y[i + 1] - x[i + 1] * y[i])

    return abs(area) / 2.0


def monte_carlo_area(polygon: Polygon, m: int) -> float:
    """
    Обчислює площу полігону методом Монте-Карло.
    m - кількість точок генерації.
    """
    # 1. Знаходимо Bounding Box (охоплюючий прямокутник)
    minx, miny, maxx, maxy = polygon.bounds
    s_box = (maxx - minx) * (maxy - miny)

    # 2. Генеруємо M випадкових точок всередині прямокутника
    random_x = np.random.uniform(minx, maxx, m)
    random_y = np.random.uniform(miny, maxy, m)

    # 3. Рахуємо кількість точок K, що потрапили всередину полігону
    k = 0
    for rx, ry in zip(random_x, random_y):
        if polygon.contains(Point(rx, ry)):
            k += 1

    # 4. Обчислюємо площу
    s_poly = s_box * (k / m)
    return s_poly