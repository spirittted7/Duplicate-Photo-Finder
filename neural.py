"""Нейросеть: картинка -> вектор признаков. Похожесть двух картинок - косинус между их векторами."""
import cv2
import numpy as np
import onnxruntime

# Нормализация
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Embedder:
    """ONNX-модель: принимает картинку, возвращает вектор длины 1."""

    def __init__(self, model_path):
        wanted = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        providers = [p for p in wanted if p in onnxruntime.get_available_providers()]
        self.session = onnxruntime.InferenceSession(model_path, providers=providers)

        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        height, width = model_input.shape[2], model_input.shape[3]
        if isinstance(height, int) and isinstance(width, int):
            self.size = (height, width)
        else:
            self.size = (224, 224)  # модель принимает любой размер: берём стандартный

    def embed(self, image):
        # Растягиваем картинку до входного размера модели (без обрезки краёв)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.size[1], self.size[0]), interpolation=cv2.INTER_AREA)
        pixels = (rgb.astype(np.float32) / 255 - MEAN) / STD
        batch = pixels.transpose(2, 0, 1)[None]  # (1, 3, высота, ширина)

        vector = self.session.run(None, {self.input_name: batch})[0][0]
        vector = vector.astype(np.float32).ravel()
        length = float(np.linalg.norm(vector))
        if length == 0 or not np.isfinite(length):
            raise ValueError("модель вернула некорректный вектор")
        return vector / length  # длина 1: тогда скалярное произведение двух векторов = косинус


def compare_vectors(matrix, sure_threshold, low_threshold):
    """
    matrix - вектора всех картинок (строка = картинка, длина каждой строки 1).
    Возвращает два списка (i, j - номера картинок, i < j):
      sure   - [(i, j, сходство %)] пары со сходством не ниже sure_threshold: это дубликаты;
      middle - [(i, j)] пары между порогами: их надо проверить каскадом.
    Пары со сходством не выше low_threshold отбрасываются.
    Считаем блоками, чтобы не держать в памяти всю таблицу n x n.
    """
    count = len(matrix)
    block_size = max(1, 2_000_000 // count)
    columns = np.arange(count)
    sure, middle = [], []

    for start in range(0, count, block_size):
        similarity = matrix[start:start + block_size] @ matrix.T * 100  # косинус в процентах
        rows = (start + np.arange(len(similarity)))[:, None]
        not_seen_yet = columns[None, :] > rows  # каждую пару берём один раз (i < j)

        sure_mask = not_seen_yet & (similarity >= sure_threshold)
        middle_mask = not_seen_yet & (similarity > low_threshold) & (similarity < sure_threshold)

        for r, c in zip(*np.nonzero(sure_mask)):
            sure.append((start + int(r), int(c), min(100.0, float(similarity[r, c]))))
        for r, c in zip(*np.nonzero(middle_mask)):
            middle.append((start + int(r), int(c)))

    return sure, middle
