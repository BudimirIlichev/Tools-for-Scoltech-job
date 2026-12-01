#!/usr/bin/env python3
"""
Анализ кластеров из xyz-файлов:
  - матрица смежности (по критерию расстояния),
  - число связей Pd-Pd, Au-Au, Pd-Au,
  - точечная группа симметрии (с учётом сортов атомов и только геометрии).

Зависимости:  pip install numpy ase pymatgen

Использование:
  python cluster_analysis.py ./папка_с_xyz
  python cluster_analysis.py ./папка --cut-pdpd 3.2 --cut-auau 3.3 --cut-pdau 3.25
  python cluster_analysis.py ./папка --sym-tol 0.1 --save-matrices
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from pymatgen.core import Molecule
from pymatgen.symmetry.analyzer import PointGroupAnalyzer
from scipy.spatial.distance import pdist, squareform

# Радиусы обрыва связи по умолчанию, Å (~1.15 * d0 объёмного металла)
DEFAULT_CUT = {
    ("Pd", "Pd"): 3.20,
    ("Au", "Au"): 3.30,
    ("Au", "Pd"): 3.25,
}


def cutoff_for(a, b, cuts, default):
    key = tuple(sorted((a, b)))
    return cuts.get(key, default)


def adjacency_matrix(symbols, positions, cuts, default_cut):
    """Матрица смежности N x N (0/1) по критерию d_ij <= r_cut(пара элементов)."""
    n = len(symbols)
    D = squareform(pdist(positions))
    A = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] <= cutoff_for(symbols[i], symbols[j], cuts, default_cut):
                A[i, j] = A[j, i] = 1
    return A, D


def count_bonds(symbols, A):
    """Подсчёт связей по типам пар."""
    counts = {}
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j]:
                key = "-".join(sorted((symbols[i], symbols[j])))
                counts[key] = counts.get(key, 0) + 1
    return counts


def is_connected(A):
    """Проверка связности графа (поиск в ширину)."""
    n = len(A)
    seen = {0}
    stack = [0]
    while stack:
        i = stack.pop()
        for j in np.nonzero(A[i])[0]:
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return len(seen) == n


def point_group(symbols, positions, tol):
    """Точечная группа (Schoenflies) по pymatgen. tol — допуск, Å."""
    mol = Molecule(symbols, positions)
    pga = PointGroupAnalyzer(mol, tolerance=tol)
    return pga.sch_symbol


def analyze_file(path, cuts, default_cut, sym_tol):
    atoms = read(str(path))  # при многокадровом xyz берётся последний кадр
    symbols = atoms.get_chemical_symbols()
    pos = atoms.get_positions()
    n = len(atoms)

    A, D = adjacency_matrix(symbols, pos, cuts, default_cut)
    bonds = count_bonds(symbols, A)
    cn = A.sum(axis=1)

    res = {
        "file": path.name,
        "formula": atoms.get_chemical_formula(),
        "N": n,
        "connected": bool(is_connected(A)) if n > 0 else False,
        "bonds_total": int(A.sum() // 2),
        "N_PdPd": bonds.get("Pd-Pd", 0),
        "N_AuAu": bonds.get("Au-Au", 0),
        "N_AuPd": bonds.get("Au-Pd", 0),
        "CN_min": int(cn.min()),
        "CN_max": int(cn.max()),
        "CN_mean": round(float(cn.mean()), 2),
    }

    # Симметрия с учётом элементов (различает гомотопы)
    try:
        res["point_group"] = point_group(symbols, pos, sym_tol)
    except Exception as e:  # noqa: BLE001
        res["point_group"] = f"error: {e}"

    # Симметрия каркаса: все атомы считаются одним элементом
    try:
        res["point_group_skeleton"] = point_group(["Pd"] * n, pos, sym_tol)
    except Exception as e:  # noqa: BLE001
        res["point_group_skeleton"] = f"error: {e}"

    return res, A, symbols


def save_matrix(path, A, symbols):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + [f"{s}{i}" for i, s in enumerate(symbols)])
        for i, row in enumerate(A):
            w.writerow([f"{symbols[i]}{i}"] + list(row))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("directory", help="папка с xyz-файлами")
    p.add_argument("--cut-pdpd", type=float, default=DEFAULT_CUT[("Pd", "Pd")])
    p.add_argument("--cut-auau", type=float, default=DEFAULT_CUT[("Au", "Au")])
    p.add_argument("--cut-pdau", type=float, default=DEFAULT_CUT[("Au", "Pd")])
    p.add_argument("--default-cut", type=float, default=3.3,
                   help="r_cut для пар других элементов, Å")
    p.add_argument("--sym-tol", type=float, default=0.3,
                   help="допуск при определении симметрии, Å (для DFT-структур 0.01-0.1)")
    p.add_argument("--save-matrices", action="store_true",
                   help="сохранить матрицы смежности в CSV (папка adjacency/)")
    p.add_argument("--recursive", action="store_true", help="искать xyz в подпапках")
    p.add_argument("-o", "--output", default="cluster_summary.csv")
    args = p.parse_args()

    folder = Path(args.directory)
    if not folder.is_dir():
        sys.exit(f"Папка не найдена: {folder}")

    pattern = "**/*.xyz" if args.recursive else "*.xyz"
    files = sorted(folder.glob(pattern))
    if not files:
        sys.exit("xyz-файлы не найдены")

    cuts = {
        ("Pd", "Pd"): args.cut_pdpd,
        ("Au", "Au"): args.cut_auau,
        ("Au", "Pd"): args.cut_pdau,
    }

    rows = []
    mat_dir = folder / "adjacency"
    if args.save_matrices:
        mat_dir.mkdir(exist_ok=True)

    for f in files:
        try:
            res, A, symbols = analyze_file(f, cuts, args.default_cut, args.sym_tol)
        except Exception as e:  # noqa: BLE001
            print(f"[!] {f.name}: ошибка чтения/анализа: {e}")
            continue
        rows.append(res)
        if args.save_matrices:
            save_matrix(mat_dir / f"{f.stem}_adj.csv", A, symbols)

        print(f"{res['file']:<28} {res['formula']:<10} N={res['N']:<3} "
              f"PdPd={res['N_PdPd']:<3} AuAu={res['N_AuAu']:<3} PdAu={res['N_AuPd']:<3} "
              f"PG={res['point_group']:<6} PG(скелет)={res['point_group_skeleton']}"
              + ("" if res["connected"] else "  [!] граф несвязный"))

    if rows:
        out = folder / args.output
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nСводная таблица: {out}")


if __name__ == "__main__":
    main()
