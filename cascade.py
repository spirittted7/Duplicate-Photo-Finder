"""Тщательная проверка одной пары картинок: pHash -> Geeqie -> Crop."""
from crop import crop_similarity, extract_features
from geeqie import best_similarity, make_grids
from hashing import phash_similar, phash_variants


class Prepared:
    """Всё, что нужно знать о картинке для сравнения. Считается один раз на картинку, а не на каждую пару."""

    def __init__(self, image):
        self.hashes = phash_variants(image)
        self.color_grids, self.gray_grids = make_grids(image)
        self.features = extract_features(image)


def check_pair(a, b, settings):
    """
    Дубликаты ли две подготовленные картинки? Возвращает (метод, сходство %) или None.
    settings - пороги из настроек пользователя (см. DEFAULT_SETTINGS в config.py).
    Если pHash нашёл сходство, сначала пробуем быстрый Geeqie. Если не вышло (или pHash не нашёл), пробуем Crop.
    """
    if phash_similar(a.hashes, b.hashes, settings["phash"]):
        similarity = best_similarity(a.color_grids, b.color_grids[0])
        if similarity >= settings["geeqie"]:
            return "Geeqie", similarity

        similarity = best_similarity(a.gray_grids, b.gray_grids[0])
        if similarity >= settings["geeqie_gray"]:
            return "Geeqie grayscale", similarity

    similarity = crop_similarity(a.features, b.features, settings["crop_percent"], settings["crop_coverage"])
    if similarity is not None:
        return "Crop", similarity

    return None
