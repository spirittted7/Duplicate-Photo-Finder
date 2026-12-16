"""
Веб-интерфейс (FastAPI). Запуск:  python app.py   (откроется http://127.0.0.1:8000)

Приложение локальное и для одного пользователя, поэтому состояние хранится в обычном словаре.
"""
import os
import subprocess
import sys
import threading
import webbrowser

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from config import BASE_DIR, DEFAULT_SETTINGS, merge_settings
from finder import find_duplicates
from groups import build_groups
from images import load_image

import uvicorn

app = FastAPI(title="Поиск дубликатов изображений")

state = {
    "running": False,   # идёт ли сейчас поиск
    "stage": "",        # что делает программа сейчас
    "done": 0,
    "total": 0,
    "error": "",
    "groups": [],       # найденные группы дубликатов
    "skipped": [],      # файлы, которые не удалось прочитать
    "notes": [],        # предупреждения
    "allowed": set(),   # файлы из результата: только их можно показывать и удалять
}


# Как называем способы поиска для пользователя
METHOD_NAMES = {
    "SHA-256": "точная копия файла",
    "Neural": "быстрая проверка",
    "Geeqie": "тщательная проверка",
    "Geeqie grayscale": "тщательная проверка",
    "Crop": "тщательная проверка",
}


class ScanRequest(BaseModel):
    folder: str
    settings: dict = {}  # настройки со страницы; недостающие берутся по умолчанию


class DeleteRequest(BaseModel):
    paths: list[str]


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.get("/api/defaults")
def defaults():
    """Настройки по умолчанию (для кнопки «Сбросить»)."""
    return DEFAULT_SETTINGS


@app.post("/api/choose-folder")
def choose_folder():
    """Открывает окно выбора папки. Окно запускается отдельным процессом."""
    code = (
        "import tkinter\n"
        "from tkinter import filedialog\n"
        "root = tkinter.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        "print(filedialog.askdirectory())\n"
    )
    try:
        answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"folder": "", "error": "Время ожидания вышло"}
    if answer.returncode != 0:
        return {"folder": "", "error": "Окно выбора папки недоступно, введите путь вручную"}
    return {"folder": answer.stdout.strip(), "error": ""}


@app.post("/api/scan")
def start_scan(request: ScanRequest):
    if state["running"]:
        raise HTTPException(status_code=409, detail="Поиск уже идёт")
    if not os.path.isdir(request.folder):
        raise HTTPException(status_code=400, detail="Папка не найдена")
    try:
        settings = merge_settings(request.settings)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    state.update(running=True, stage="Запуск", done=0, total=0, error="",
                 groups=[], skipped=[], notes=[], allowed=set())
    threading.Thread(target=run_scan, args=(request.folder, settings), daemon=True).start()
    return {"started": True}


def run_scan(folder, settings):
    """Выполняется в отдельном потоке, чтобы страница могла показывать ход работы."""

    def progress(stage, done=0, total=0):
        state.update(stage=stage, done=done, total=total)

    try:
        result = find_duplicates(folder, settings, progress)
        groups = build_groups(result.matches)
        state["groups"] = groups
        state["skipped"] = result.skipped
        state["notes"] = result.notes
        state["allowed"] = {path for group in groups for path in group["paths"]}
    except Exception as error:
        state["error"] = str(error)
    finally:
        state["running"] = False


@app.get("/api/status")
def status():
    return {
        "running": state["running"],
        "stage": state["stage"],
        "done": state["done"],
        "total": state["total"],
        "error": state["error"],
    }


@app.get("/api/result")
def result():
    page_groups = []
    for group in state["groups"]:
        files = []
        for path in group["paths"]:
            files.append({
                "path": path,
                "name": os.path.basename(path),
                "folder": os.path.dirname(path),
                "size_kb": file_size_kb(path),
            })
        methods = sorted({METHOD_NAMES[method] for method in group["methods"]})
        page_groups.append({"files": files, "methods": methods})
    return {"groups": page_groups, "skipped": state["skipped"], "notes": state["notes"]}


def file_size_kb(path):
    try:
        return round(os.path.getsize(path) / 1024)
    except OSError:
        return 0


def check_allowed(path):
    if path not in state["allowed"]:
        raise HTTPException(status_code=404, detail="Файл не из результатов поиска")


@app.get("/thumb")
def thumbnail(path: str):
    """Уменьшенная копия картинки для таблицы."""
    check_allowed(path)
    image = load_image(path)
    height, width = image.shape[:2]
    scale = min(1.0, 300 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(content=encoded.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/image")
def full_image(path: str):
    check_allowed(path)
    return FileResponse(path)


@app.post("/api/delete")
def delete_files(request: DeleteRequest):
    """Удаляет файлы с диска. Защита: только файлы из результатов и никогда не все файлы группы."""
    to_delete = set(request.paths)
    deleted, errors = [], []

    for path in to_delete:
        if path not in state["allowed"]:
            errors.append(f"{path}: файла нет в результатах поиска")
    to_delete = {path for path in to_delete if path in state["allowed"]}

    # Если запрос удалил бы все файлы группы, из группы ничего не удаляем
    for group in state["groups"]:
        if all(path in to_delete for path in group["paths"]):
            errors.append(f"Группа с файлом {group['paths'][0]}: нельзя удалить все файлы, один должен остаться")
            to_delete -= set(group["paths"])

    for path in sorted(to_delete):
        try:
            os.remove(path)
            deleted.append(path)
        except OSError as error:
            errors.append(f"{path}: {error}")

    # Убираем удалённые файлы из состояния; группы из одного файла больше не нужны
    for group in state["groups"]:
        group["paths"] = [path for path in group["paths"] if path not in deleted]
    state["groups"] = [group for group in state["groups"] if len(group["paths"]) >= 2]
    state["allowed"] = {path for group in state["groups"] for path in group["paths"]}

    return {"deleted": deleted, "errors": errors}


if __name__ == "__main__":
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
