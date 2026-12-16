"""Объединяет найденные пары в группы: если A похожа на B, а B на C, то A, B и C - одна группа."""
import os


def build_groups(matches):
    """
    Возвращает список групп. Группа - словарь:
      "paths"   - файлы группы; первый (самый большой по размеру файла) считается оригиналом;
      "methods" - какими методами найдены совпадения в этой группе.
    """
    parent = {}  # для каждого файла - «представитель» его группы

    def find_root(path):
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    for match in matches:
        for path in (match.path1, match.path2):
            parent.setdefault(path, path)
        parent[find_root(match.path1)] = find_root(match.path2)

    paths_by_group = {}
    for path in parent:
        paths_by_group.setdefault(find_root(path), []).append(path)

    methods_by_group = {}
    for match in matches:
        methods_by_group.setdefault(find_root(match.path1), set()).add(match.method)

    groups = []
    for root, paths in paths_by_group.items():
        paths.sort(key=file_size, reverse=True)
        groups.append({"paths": paths, "methods": sorted(methods_by_group.get(root, []))})

    # Большие группы - первыми, остальные по имени первого файла
    groups.sort(key=lambda group: (-len(group["paths"]), group["paths"][0]))
    return groups


def file_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0
