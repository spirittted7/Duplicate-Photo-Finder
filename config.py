"""Все настройки в одном месте."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif")
WORKERS = os.cpu_count() or 2  # сколько потоков использовать

# --- Нейросеть. Файл кладётся в папку models.
MODEL_PATH = os.environ.get("DUPLICATE_MODEL", os.path.join(BASE_DIR, "models", "dinov2_base.onnx"))

# --- Настройки, которые пользователь может менять на странице (значения по умолчанию).
# Быстрая проверка - нейросеть; тщательная - pHash -> Geeqie -> Crop. Пороги в процентах.
DEFAULT_SETTINGS = {
    "use_fast": True,       # включить быструю проверку
    "use_thorough": False,  # включить тщательную проверку
    "fast_sure": 70,        # быстрая проверка: от этого сходства пара сразу считается дубликатом
    "fast_min": 10,         # быстрая проверка: не выше этого сходства пара отбрасывается
                            # пары между двумя порогами отдаются тщательной проверке (если она включена)
    "phash": 70,            # тщательная: общий вид, предварительная проверка
    "geeqie": 90,           # тщательная: сходство по цвету
    "geeqie_gray": 90,      # тщательная: сходство по яркости (чёрно-белое)
    "crop_percent": 90,     # тщательная, обрезки: какая доля найденных точек должна совпасть
    "crop_coverage": 10,    # тщательная, обрезки: какую часть кадра должны занимать совпавшие точки
}

SETTING_NAMES = {
    "fast_sure": "порог «дубликат» (быстрая проверка)",
    "fast_min": "порог «разные» (быстрая проверка)",
    "phash": "общий вид",
    "geeqie": "сходство по цвету",
    "geeqie_gray": "сходство по яркости",
    "crop_percent": "обрезки: доля совпавших точек",
    "crop_coverage": "обрезки: доля кадра",
}


def merge_settings(user_settings):
    """Берёт настройки пользователя, добавляет недостающие значения по умолчанию и проверяет их."""
    settings = dict(DEFAULT_SETTINGS)
    for key, value in user_settings.items():
        if key not in DEFAULT_SETTINGS:
            raise ValueError(f"Неизвестная настройка: {key}")
        settings[key] = value

    for key in ("use_fast", "use_thorough"):
        settings[key] = bool(settings[key])
    for key, name in SETTING_NAMES.items():
        try:
            settings[key] = float(settings[key])
        except (TypeError, ValueError):
            raise ValueError(f"Значение «{name}» должно быть числом")
        if not 0 <= settings[key] <= 100:
            raise ValueError(f"Значение «{name}» должно быть от 0 до 100")

    if not settings["use_fast"] and not settings["use_thorough"]:
        raise ValueError("Выберите хотя бы один способ проверки")
    if settings["fast_min"] >= settings["fast_sure"]:
        raise ValueError("Порог «разные» должен быть меньше порога «дубликат»")
    return settings


# --- Crop (поиск обрезанных копий через SIFT)
CROP_RATIO = 0.7                 # тест Лоу: меньше - строже отбор совпадающих точек
CROP_MIN_MATCHES = 10            # минимум хороших совпадений точек
CROP_MIN_INLIERS = 10            # минимум точек, согласованных между собой (RANSAC)
CROP_RANSAC_PIXELS = 5.0         # допуск RANSAC в пикселях
CROP_MIN_SCALE = 0.1             # допустимый масштаб между картинками
CROP_MAX_SCALE = 10.0
CROP_PREFILTER_POINTS = 200      # быстрая проверка по этому числу самых сильных точек...
CROP_PREFILTER_MIN_MATCHES = 3   # ...должно найтись не меньше такого числа совпадений
SIFT_MAX_SIDE = 1024             # SIFT считается на копии с такой длинной стороной
SIFT_MAX_POINTS = 2000           # максимум точек на картинку
