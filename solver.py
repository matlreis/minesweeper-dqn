from math import comb
import numpy as np


def _neighbors(size, y, x):
    """Coordenadas dos vizinhos que estão dentro do tabuleiro"""
    return [(y + dy, x + dx)
            for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            if (dy, dx) != (0, 0) and 0 <= y + dy < size and 0 <= x + dx < size]


def _enumerate_component(cells, constraints, max_mines):
    """Enumera todas as distribuições de minas de um componente que satisfazem suas restrições.

    cells: índices das células do componente
    constraints: lista de (índices das células da restrição, nº de minas exigido)
    Retorna:
        totals[k]: quantas distribuições têm exatamente k minas
        per_cell[k][i]: dessas, em quantas a i-ésima célula tem mina
    """
    n = len(cells)
    position = {cell: i for i, cell in enumerate(cells)}
    cons_vars = [[position[c] for c in cs] for cs, _ in constraints]
    remaining = [target for _, target in constraints]  # minas que ainda faltam em cada restrição
    free = [len(vs) for vs in cons_vars]               # células ainda sem valor em cada restrição
    var_cons = [[] for _ in range(n)]                  # restrições em que cada célula aparece
    for j, vs in enumerate(cons_vars):
        for v in vs:
            var_cons[v].append(j)

    totals = [0] * (max_mines + 1)
    per_cell = [[0] * n for _ in range(max_mines + 1)]
    mines = []  # células com mina na atribuição parcial atual

    def search(i):
        if i == n:
            k = len(mines)
            totals[k] += 1
            row = per_cell[k]
            for v in mines:
                row[v] += 1
            return
        for value in (0, 1):
            if value == 1 and len(mines) == max_mines:
                continue
            for j in var_cons[i]:
                free[j] -= 1
                remaining[j] -= value
            # Poda: nenhuma restrição pode ficar com minas a mais, nem com mais minas faltando do que células livres
            if all(0 <= remaining[j] <= free[j] for j in var_cons[i]):
                if value:
                    mines.append(i)
                search(i + 1)
                if value:
                    mines.pop()
            for j in var_cons[i]:
                free[j] += 1
                remaining[j] += value

    search(0)
    return totals, per_cell


def mine_probabilities(revealed, counts, n_mines):
    """Probabilidade exata de mina em cada célula não revelada.

    revealed: máscara booleana (size, size) das células reveladas
    counts: números do tabuleiro (só os das células reveladas são usados)
    n_mines: total de minas do tabuleiro
    Retorna um array (size, size); as células reveladas ficam com 0 (não são usadas).
    """
    size = revealed.shape[0]
    unknown = ~revealed
    n_unknown = int(unknown.sum())

    # 1. Restrições dos números revelados
    constraints = []
    for y in range(size):
        for x in range(size):
            if revealed[y, x]:
                cells = [ny * size + nx for ny, nx in _neighbors(size, y, x) if unknown[ny, nx]]
                if cells:
                    constraints.append((cells, int(counts[y, x])))

    frontier = sorted({c for cells, _ in constraints for c in cells})
    n_other = n_unknown - len(frontier)  # células não reveladas sem nenhum número vizinho

    # 2. Componentes: células ligadas por restrições em comum (union-find)
    parent = {c: c for c in frontier}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for cells, _ in constraints:
        root = find(cells[0])
        for c in cells[1:]:
            other = find(c)
            if other != root:
                parent[other] = root

    groups = {}
    for c in frontier:
        groups.setdefault(find(c), {"cells": [], "constraints": []})["cells"].append(c)
    for cells, target in constraints:
        groups[find(cells[0])]["constraints"].append((cells, target))

    components = []
    for group in groups.values():
        totals, per_cell = _enumerate_component(group["cells"], group["constraints"], n_mines)
        components.append((group["cells"], totals, per_cell))

    # 3. Combinação dos componentes (produto de polinômios: coeficiente k = nº de formas de ter k minas)
    def convolve(a, b):
        out = [0] * (n_mines + 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if i + j > n_mines:
                        break
                    out[i + j] += ai * bj
        return out

    other_poly = [comb(n_other, k) for k in range(n_mines + 1)]  # minas entre as células sem restrição

    def product(skip=None):
        result = [1] + [0] * n_mines
        for idx, (_, totals, _) in enumerate(components):
            if idx != skip:
                result = convolve(result, totals)
        return result

    probabilities = np.zeros((size, size))

    # 4a. Células de fronteira: ponderam cada componente pelas formas de distribuir o resto das minas
    for idx, (cells, totals, per_cell) in enumerate(components):
        rest = convolve(product(skip=idx), other_poly)
        z = sum(totals[k] * rest[n_mines - k] for k in range(n_mines + 1))
        if z == 0:
            raise ValueError("Tabuleiro inconsistente: nenhuma distribuição de minas é compatível")
        for i, cell in enumerate(cells):
            mine_ways = sum(per_cell[k][i] * rest[n_mines - k] for k in range(n_mines + 1))
            probabilities[divmod(cell, size)] = mine_ways / z

    # 4b. Células fora da fronteira: todas têm a mesma probabilidade (nº esperado de minas / nº de células)
    if n_other > 0:
        front = product()
        ways = [other_poly[k] * front[n_mines - k] for k in range(n_mines + 1)]
        z = sum(ways)
        if z == 0:
            raise ValueError("Tabuleiro inconsistente: nenhuma distribuição de minas é compatível")
        p_other = sum(k * w for k, w in enumerate(ways)) / (n_other * z)
        frontier_set = set(frontier)
        for y in range(size):
            for x in range(size):
                if unknown[y, x] and (y * size + x) not in frontier_set:
                    probabilities[y, x] = p_other

    return probabilities