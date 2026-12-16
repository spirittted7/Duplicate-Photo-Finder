"""Сравнение «как в Geeqie»: картинка уменьшается до сетки 32x32 из средних цветов."""
import cv2
import numpy as np


def to_grid(image):
    """Средний цвет каждого блока (INTER_AREA усредняет по площади)."""
    return cv2.resize(image.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)


def eight_orientations(grid):
    """4 поворота и 4 зеркальных варианта сетки."""
    mirrored = np.fliplr(grid)
    flipped = np.flipud(grid)
    return [
        grid,
        np.rot90(grid, -1),
        np.rot90(grid, 2),
        np.rot90(grid, 1),
        mirrored,
        flipped,
        np.rot90(mirrored, -1),
        np.rot90(flipped, -1),
    ]


def make_grids(image):
    """Сетки картинки во всех 8 ориентациях: цветные и чёрно-белые. Считаются один раз на картинку."""
    color = np.stack(eight_orientations(to_grid(image)))
    gray = np.stack(eight_orientations(to_grid(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))))
    return color, gray


def best_similarity(grids, other_grid):
    """
    Сходство в процентах: лучшая из 8 ориентаций первой картинки против оригинала второй.
    100 - одинаковые, 0 - чёрное против белого.
    """
    average_difference = np.abs(grids - other_grid).reshape(len(grids), -1).mean(axis=1)
    smallest = float(average_difference.min())
    return (1 - smallest / 255) * 100
