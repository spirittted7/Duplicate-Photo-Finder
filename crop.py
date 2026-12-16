"""Поиск обрезанных копий: SIFT-точки, тест Лоу, RANSAC (одно геометрическое преобразование для точек)."""
import cv2
import numpy as np

from config import (
    CROP_MAX_SCALE, CROP_MIN_INLIERS, CROP_MIN_MATCHES, CROP_MIN_SCALE, CROP_PREFILTER_MIN_MATCHES,
    CROP_PREFILTER_POINTS, CROP_RANSAC_PIXELS, CROP_RATIO, SIFT_MAX_POINTS, SIFT_MAX_SIDE,
)


class Features:
    """SIFT-признаки одной картинки."""

    def __init__(self, points, descriptors, size):
        self.points = points            # координаты точек, сильнейшие первыми
        self.descriptors = descriptors  # «паспорта» точек (None, если точек нет)
        self.size = size                # (ширина, высота) картинки, на которой считали SIFT


def extract_features(image):
    # Большие картинки уменьшаем
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > SIFT_MAX_SIDE:
        scale = SIFT_MAX_SIDE / longest
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    size = (image.shape[1], image.shape[0])

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=SIFT_MAX_POINTS)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) == 0:
        return Features(np.empty((0, 2), dtype=np.float32), None, size)

    # Сортируем по силе отклика: быстрая проверка берёт первые точки, они должны быть самыми сильными
    order = np.argsort([-point.response for point in keypoints])
    points = np.float32([keypoints[i].pt for i in order])
    return Features(points, np.ascontiguousarray(descriptors[order]), size)


def match_points(descriptors1, descriptors2):
    """
    Для каждой точки первой картинки ищем две ближайшие во второй (kNN, k=2).
    Совпадение надёжное, если ближайшая заметно ближе второй (тест Лоу).
    Возвращает два списка номеров: точки первой картинки и соответствующие точки второй.
    """
    if len(descriptors2) < 2:
        return [], []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    first, second = [], []
    for pair in matcher.knnMatch(descriptors1, descriptors2, k=2):
        if len(pair) == 2 and pair[0].distance < CROP_RATIO * pair[1].distance:
            first.append(pair[0].queryIdx)
            second.append(pair[0].trainIdx)
    return first, second


def coverage(points, size):
    """Какую долю площади кадра занимают точки (площадь их выпуклой оболочки)."""
    if len(points) < 3:
        return 0.0
    hull = cv2.convexHull(points.astype(np.float32))
    return float(cv2.contourArea(hull) / (size[0] * size[1]))


def crop_similarity(a, b, inlier_percent, min_coverage_percent):
    """
    Одна картинка - копия или обрезок другой? Возвращает долю согласованных точек (в %) или None.
    a и b - объекты Features; inlier_percent - какая доля точек должна совпасть;
    min_coverage_percent - какую часть кадра должны занимать совпавшие точки.
    """
    if a.descriptors is None or b.descriptors is None:
        return None
    if len(a.points) > len(b.points):
        a, b = b, a  # «запросом» делаем картинку с меньшим числом точек (обычно это обрезок)

    # 1. Быстрая проверка по самым сильным точкам: отсеивает почти все разные картинки
    few_a = a.descriptors[:CROP_PREFILTER_POINTS]
    few_b = b.descriptors[:CROP_PREFILTER_POINTS]
    if len(match_points(few_a, few_b)[0]) < CROP_PREFILTER_MIN_MATCHES:
        return None

    # 2. Полное сопоставление точек
    first, second = match_points(a.descriptors, b.descriptors)
    if len(first) < CROP_MIN_MATCHES:
        return None

    # 3. RANSAC: ищем одно преобразование, под которое подходит как можно больше совпадений
    points_a = a.points[first]
    points_b = b.points[second]
    try:
        homography, mask = cv2.findHomography(
            points_a.reshape(-1, 1, 2), points_b.reshape(-1, 1, 2), cv2.RANSAC, CROP_RANSAC_PIXELS
        )
    except cv2.error:
        return None
    if homography is None or mask is None:
        return None

    inlier_mask = mask.ravel().astype(bool)
    inliers = int(inlier_mask.sum())
    percent = inliers / len(first) * 100
    if percent < inlier_percent or inliers < CROP_MIN_INLIERS:
        return None

    # 4. Совпавшие точки должны покрывать заметную часть кадра, а не маленькое пятно
    #    (иначе одинаковый узор на маленьком участке двух разных фото сойдёт за копию)
    covered = max(coverage(points_a[inlier_mask], a.size), coverage(points_b[inlier_mask], b.size))
    if covered < min_coverage_percent / 100:
        return None

    # 5. Масштаб преобразования должен быть разумным (не «схлопывание» картинки в линию)
    scale = float(np.sqrt(abs(np.linalg.det(homography[:2, :2]))))
    if not CROP_MIN_SCALE <= scale <= CROP_MAX_SCALE:
        return None

    return percent
