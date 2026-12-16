"""Поиск файлов и загрузка картинок."""
import os

import cv2
import numpy as np

from config import IMAGE_EXTENSIONS


def find_images(folder):
    """Все картинки в папке и во вложенных папках (список путей, отсортированный)."""
    paths = []
    for root, _, names in os.walk(folder):
        for name in names:
            if not name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            path = os.path.join(root, name)
            try:
                if os.path.isfile(path) and os.path.getsize(path) > 0:
                    paths.append(path)
            except OSError:
                pass  # файл исчез или недоступен
    return sorted(paths)


def load_image(path):
    """Читает картинку в формате BGR. Через imdecode, потому что cv2.imread не открывает пути с кириллицей."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("файл повреждён или формат не поддерживается")
    return image
