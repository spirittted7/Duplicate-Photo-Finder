"""
Поиск дубликатов в папке. Этапы:
  1. SHA-256: файлы с одинаковым содержимым (всегда).
  2. Быстрая проверка (нейросеть), если включена: пары со сходством от fast_sure сразу дубликаты,
     не выше fast_min отбрасываются.
  3. Тщательная проверка (pHash -> Geeqie -> Crop), если включена: проверяет все остальные пары
     (если быстрая проверка выключена - вообще все пары).
"""
import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from cascade import Prepared, check_pair
from config import DEFAULT_SETTINGS, MODEL_PATH, WORKERS
from hashing import sha256_of_file
from images import find_images, load_image
from neural import Embedder, compare_vectors


class Match:
    """Найденная пара дубликатов."""

    def __init__(self, path1, path2, method, similarity):
        self.path1 = path1
        self.path2 = path2
        self.method = method          # SHA-256, Neural, Geeqie, Geeqie grayscale или Crop
        self.similarity = similarity  # в процентах


class ScanResult:
    def __init__(self):
        self.matches = []  # список Match
        self.skipped = []  # что не удалось прочитать: строки "путь - причина"
        self.notes = []    # предупреждения для пользователя


def do_nothing(stage, done=0, total=0):
    pass


def find_duplicates(folder, settings=None, progress=do_nothing):
    """
    settings - настройки из config.merge_settings (по умолчанию DEFAULT_SETTINGS).
    progress(этап, сделано, всего) - необязательная функция, чтобы показывать ход работы.
    """
    if settings is None:
        settings = DEFAULT_SETTINGS
    result = ScanResult()

    progress("Ищу файлы")
    paths = find_images(folder)

    unique = sha_stage(paths, result, progress)
    if len(unique) < 2:
        return result

    pairs_for_thorough = None  # пары, которые нужно проверить тщательно; None - пока не определены
    if settings["use_fast"]:
        pairs_for_thorough = fast_stage(unique, result, progress, settings)
        if pairs_for_thorough is None and not settings["use_thorough"]:
            raise ValueError(result.notes[-1] + " Включите тщательную проверку или положите файл модели.")

    if not settings["use_thorough"]:
        return result  # пары между порогами быстрой проверки дубликатами не считаются

    if pairs_for_thorough is None:  # быстрой проверки нет (выключена или недоступна): проверяем все пары
        pairs_for_thorough = list(itertools.combinations(range(len(unique)), 2))
    thorough_stage(unique, pairs_for_thorough, result, progress, settings)
    return result


def sha_stage(paths, result, progress):
    """Находит точные копии. Возвращает список файлов без копий (по одному файлу на каждое содержимое)."""
    first_with_hash = {}  # хэш -> первый файл с таким содержимым
    unique = []

    for number, path in enumerate(paths, start=1):
        progress("SHA-256", number, len(paths))
        try:
            digest = sha256_of_file(path)
        except OSError as error:
            result.skipped.append(f"{path} - {error}")
            continue

        if digest in first_with_hash:
            result.matches.append(Match(first_with_hash[digest], path, "SHA-256", 100.0))
        else:
            first_with_hash[digest] = path
            unique.append(path)
    return unique


def fast_stage(unique, result, progress, settings):
    """
    Быстрая проверка (нейросеть): считает вектора и сравнивает все пары. Уверенные дубликаты сразу кладёт в результат.
    Возвращает пары (i, j), которые остались неясными (i, j - номера в списке unique),
    или None, если нейросеть недоступна.
    """
    count = len(unique)
    embedder = load_embedder(result)
    if embedder is None:
        return None

    def embed_file(path):
        try:
            return embedder.embed(load_image(path)), ""
        except Exception as error:
            return None, str(error)

    vectors = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for number, (vector, error) in enumerate(pool.map(embed_file, unique), start=1):
            progress("Быстрая проверка: анализирую картинки", number, count)
            vectors.append(vector)
            if error:
                result.skipped.append(f"{unique[number - 1]} - {error}")

    progress("Быстрая проверка: сравниваю пары")
    with_vector = [i for i in range(count) if vectors[i] is not None]
    unclear_pairs = []

    if len(with_vector) >= 2:
        matrix = np.stack([vectors[i] for i in with_vector])
        sure, middle = compare_vectors(matrix, settings["fast_sure"], settings["fast_min"])
        for i, j, similarity in sure:
            result.matches.append(Match(unique[with_vector[i]], unique[with_vector[j]], "Neural", similarity))
        for i, j in middle:
            unclear_pairs.append((with_vector[i], with_vector[j]))

    # Картинки без вектора нейросеть оценить не смогла: все их пары остаются неясными
    for i in range(count):
        if vectors[i] is not None:
            continue
        for j in range(count):
            # пару (i, j) добавляем один раз: если j тоже без вектора, берём её только при j > i
            if j > i or (j < i and vectors[j] is not None):
                unclear_pairs.append((min(i, j), max(i, j)))
    return unclear_pairs


def load_embedder(result):
    """Загружает модель нейросети. Если её нет, добавляет предупреждение и возвращает None."""
    if not os.path.isfile(MODEL_PATH):
        result.notes.append(f"Файл модели не найден: {MODEL_PATH}. Быстрая проверка пропущена.")
        return None
    try:
        return Embedder(MODEL_PATH)
    except Exception as error:
        result.notes.append(f"Не удалось загрузить модель ({error}). Быстрая проверка пропущена.")
        return None


def thorough_stage(unique, pairs, result, progress, settings):
    """Тщательная проверка пар: pHash -> Geeqie -> Crop."""
    # Готовим только те картинки, которые есть хотя бы в одной паре
    needed = sorted({index for pair in pairs for index in pair})

    def prepare(index):
        try:
            return Prepared(load_image(unique[index])), ""
        except Exception as error:
            return None, str(error)

    prepared = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for number, (item, error) in enumerate(pool.map(prepare, needed), start=1):
            progress("Тщательная проверка: готовлю картинки", number, len(needed))
            if item is None:
                result.skipped.append(f"{unique[needed[number - 1]]} - {error}")
            else:
                prepared[needed[number - 1]] = item

    pairs = [(i, j) for i, j in pairs if i in prepared and j in prepared]

    def check(pair):
        i, j = pair
        try:
            return check_pair(prepared[i], prepared[j], settings), ""
        except Exception as error:
            return None, str(error)

    # Пары проверяем порциями, чтобы не создавать миллионы задач сразу
    chunk_size = 2000
    with ThreadPoolExecutor(WORKERS) as pool:
        for start in range(0, len(pairs), chunk_size):
            progress("Тщательная проверка: сравниваю пары", start, len(pairs))
            chunk = pairs[start:start + chunk_size]
            for (i, j), (found, error) in zip(chunk, pool.map(check, chunk)):
                if error:
                    result.skipped.append(f"{unique[i]} и {unique[j]} - {error}")
                elif found:
                    method, similarity = found
                    result.matches.append(Match(unique[i], unique[j], method, similarity))
    progress("Тщательная проверка: сравниваю пары", len(pairs), len(pairs))
