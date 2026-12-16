"""SHA-256 (точные копии файлов) и pHash (похожие по общему виду картинки)."""
import hashlib

import cv2
import imagehash
import numpy as np
from PIL import Image


def sha256_of_file(path):
    sha = hashlib.sha256()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(1024 * 1024)  # читаем кусками по 1 МБ, чтобы не грузить файл целиком
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()


def phash_variants(image):
    """
    pHash картинки в 8 ориентациях: 4 поворота и их зеркальные отражения.
    Возвращает список из 8 чисел по 64 бита; первое число - оригинальная ориентация.
    Поворачиваем не саму картинку, а её миниатюру 32x32: так намного быстрее.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    thumb = np.asarray(Image.fromarray(rgb).convert("L").resize((32, 32), Image.LANCZOS))

    rotated = [np.rot90(thumb, k) for k in range(4)]
    mirrored = [np.fliplr(r) for r in rotated]

    hashes = []
    for variant in rotated + mirrored:
        picture = Image.fromarray(np.ascontiguousarray(variant))
        hashes.append(int(str(imagehash.phash(picture)), 16))
    return hashes


def bits_different(hash1, hash2):
    return bin(hash1 ^ hash2).count("1")


def phash_similar(hashes1, hashes2, threshold_percent):
    """
    Похожи ли картинки: какая-то ориентация одной совпадает с оригиналом другой.
    Порог 70% означает, что из 64 бит может различаться int(64 * 0.30) = 19.
    """
    max_different_bits = int(64 * (1 - threshold_percent / 100))
    for h in hashes1:
        if bits_different(h, hashes2[0]) <= max_different_bits:
            return True
    for h in hashes2:
        if bits_different(h, hashes1[0]) <= max_different_bits:
            return True
    return False
