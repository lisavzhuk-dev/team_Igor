import numpy as np


def initialize_particles(n=16, spacing=1.2):
    """
    Создаёт начальное состояние системы частиц.

    Параметры:
        n (int): количество частиц (по умолчанию 16)
        spacing (float): расстояние между соседними частицами на решётке

    Возвращает:
        positions (np.ndarray): координаты, форма (n, 2)
        velocities (np.ndarray): скорости, форма (n, 2)
        masses (np.ndarray): массы, форма (n,)
    """
    # Определяем размер квадратной сетки:
    # ceil(sqrt(n)) — ближайший квадрат сверху.
    # Для n=16 -> 4, для n=10 -> 4.
    side = int(np.ceil(np.sqrt(n)))

    # Список, куда будем складывать координаты частиц.
    positions_list = []

    # Сдвиг сетки от левого нижнего угла (0,0), чтобы частицы не лежали ровно на стенках коробки.
    offset = 0.5

    # Двойной цикл по узлам квадратной решётки side x side.
    for i in range(side):
        for j in range(side):
            # Добавляем частицу, только пока не набрали n штук (важно, если n не полный квадрат, например 10).
            if len(positions_list) < n:
                # Координаты узла:
                # x = i * spacing + offset
                # y = j * spacing + offset
                positions_list.append(
                    [i * spacing + offset, j * spacing + offset]
                )

    # Преобразуем список координат в NumPy-массив float формы (n, 2).
    positions = np.array(positions_list, dtype=float)

    # Начальные скорости: случайные из нормального распределения
    # со средним 0 и стандартным отклонением 0.5.
    # Форма (n, 2) — по две компоненты (vx, vy) на частицу.
    # Это даёт системе ненулевую начальную температуру.
    velocities = np.random.normal(0, 0.5, (n, 2))

    # Массы всех частиц равны 1 (приведённые единицы, m = 1).
    # Форма (n,).
    masses = np.ones(n)

    # Возвращаем три массива, согласованных с интерфейсами остальных модулей.
    return positions, velocities, masses
