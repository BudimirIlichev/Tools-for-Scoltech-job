#!/usr/bin/env python3
"""
Пакетный рендер структур в PNG через AgloView (без диалогов, один процесс).

Запускать из активированного .venv, где установлен agloview:

    python batch_render.py xyz OUTPNGs --limit 5        # пробный прогон на 5 файлах
    python batch_render.py xyz OUTPNGs                  # все файлы

Уже готовые PNG пропускаются, поэтому после остановки можно просто запустить заново.
Ошибки пишутся в <output_dir>/failed.log.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QApplication
from vtk import vtkWindowToImageFilter, vtkPNGWriter, vtkImageResize

from agloview.viewer import MainWindow, load_structures

# Заглушка, чтобы создать окно до загрузки первого настоящего файла
DUMMY = [[[{"element": "H", "pos": [0.0, 0.0, 0.0], "charge": 0.0}], "", [], None]]


def save_png(viewer, fn, target_w, target_h, background):
    """Копия логики MoleculeViewer.save_image без диалогов."""
    rw = viewer.render_window
    ren = viewer.renderer

    Path(fn).parent.mkdir(parents=True, exist_ok=True)

    cur_w, cur_h = rw.GetSize()
    scale = max(1, int(np.ceil(max(target_w / cur_w, target_h / cur_h))))

    old_bg = ren.GetBackground()
    old_bg2 = ren.GetBackground2()
    old_grad = ren.GetGradientBackground()
    old_alpha_planes = rw.GetAlphaBitPlanes()
    old_bg_alpha = ren.GetBackgroundAlpha() if hasattr(ren, "GetBackgroundAlpha") else None
    transparent = background == "transparent"

    try:
        if background == "white":
            ren.SetGradientBackground(False)
            ren.SetBackground(1.0, 1.0, 1.0)
            ren.SetBackground2(1.0, 1.0, 1.0)
        elif transparent:
            rw.SetAlphaBitPlanes(1)
            ren.SetGradientBackground(False)
            ren.SetBackground(1.0, 1.0, 1.0)
            ren.SetBackground2(1.0, 1.0, 1.0)
            if hasattr(ren, "SetBackgroundAlpha"):
                ren.SetBackgroundAlpha(0.0)

        rw.SetMultiSamples(8)
        rw.Render()

        w2i = vtkWindowToImageFilter()
        w2i.SetInput(rw)
        w2i.SetScale(scale)
        if transparent:
            w2i.SetInputBufferTypeToRGBA()
        else:
            w2i.SetInputBufferTypeToRGB()
        w2i.ReadFrontBufferOff()
        w2i.Update()

        resize = vtkImageResize()
        resize.SetInputConnection(w2i.GetOutputPort())
        resize.SetResizeMethodToOutputDimensions()
        resize.SetOutputDimensions(target_w, target_h, 1)
        resize.InterpolateOn()
        resize.Update()

        writer = vtkPNGWriter()
        writer.SetFileName(str(fn))
        writer.SetInputConnection(resize.GetOutputPort())
        writer.SetCompressionLevel(9)
        writer.Write()
    finally:
        ren.SetBackground(*old_bg)
        ren.SetBackground2(*old_bg2)
        ren.SetGradientBackground(old_grad)
        rw.SetAlphaBitPlanes(old_alpha_planes)
        if old_bg_alpha is not None and hasattr(ren, "SetBackgroundAlpha"):
            ren.SetBackgroundAlpha(old_bg_alpha)
        rw.Render()


def main():
    ap = argparse.ArgumentParser(description="Пакетный рендер структур AgloView в PNG")
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--pattern", default="*.xyz", help="маска файлов (по умолчанию *.xyz)")
    ap.add_argument("--recursive", action="store_true", help="искать во вложенных папках")
    ap.add_argument("--limit", type=int, default=0, help="обработать только первые N файлов (для теста)")
    ap.add_argument("--width", type=int, default=2400, help="ширина PNG")
    ap.add_argument("--height", type=int, default=1800, help="высота PNG")
    ap.add_argument("--background", choices=["current", "white", "transparent"],
                    default="white", help="фон картинки")
    ap.add_argument("--all-structures", action="store_true",
                    help="сохранять все структуры файла (name_001.png, ...), по умолчанию только первую")
    ap.add_argument("--labels", action="store_true", help="подписи элементов")
    ap.add_argument("--charges", action="store_true", help="подписи зарядов")
    ap.add_argument("--color-by-charge", action="store_true", help="раскраска по заряду")
    ap.add_argument("--atom-quality", type=int, default=None)
    ap.add_argument("--bond-quality", type=int, default=None)
    ap.add_argument("--view-width", type=int, default=800,
                    help="ширина окна просмотра в пикселях (высота считается по пропорциям картинки)")
    args = ap.parse_args()

    in_dir = args.input_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    finder = in_dir.rglob if args.recursive else in_dir.glob
    files = sorted(p for p in finder(args.pattern) if p.is_file())
    if args.limit:
        files = files[:args.limit]
    total = len(files)
    if total == 0:
        sys.exit("Файлы не найдены")
    print(f"Найдено файлов: {total}")

    app = QApplication(sys.argv[:1])
    window = MainWindow(DUMMY)
    viewer = window.viewer

    viewer.show_labels = args.labels
    viewer.show_charges = args.charges
    viewer.charge_gradient = args.color_by_charge
    if args.atom_quality:
        viewer.atom_quality = args.atom_quality
    if args.bond_quality:
        viewer.bond_quality = args.bond_quality

    # Окно с пропорциями будущей картинки, чтобы изображение не искажалось
    view_w = args.view_width
    view_h = int(round(view_w * args.height / args.width))
    window.show()
    window.vtk_widget.setFixedSize(view_w, view_h)
    window.adjustSize()
    app.processEvents()

    log_path = out_dir / "failed.log"
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    start = time.time()

    with open(log_path, "a", encoding="utf-8") as log:
        for i, f in enumerate(files, 1):
            status = "ok"
            try:
                rel = f.relative_to(in_dir)
                structs = [s for s in load_structures(str(f)) if s[0]]
                if not structs:
                    raise ValueError("в файле не найдено атомов")
                if not args.all_structures:
                    structs = structs[:1]

                done_any = False
                for k, s in enumerate(structs):
                    name = rel.stem if len(structs) == 1 else f"{rel.stem}_{k + 1:03d}"
                    out = out_dir / rel.parent / f"{name}.png"
                    if out.exists() and out.stat().st_size > 0:
                        continue
                    viewer.atoms = s[0]
                    viewer.A_matrix = s[2]
                    viewer.update()
                    app.processEvents()
                    save_png(viewer, out, args.width, args.height, args.background)
                    if not out.exists() or out.stat().st_size == 0:
                        raise RuntimeError("картинка не создана")
                    done_any = True
                if not done_any:
                    status = "skipped"
            except Exception as e:
                status = "failed"
                log.write(f"{f}\t{type(e).__name__}: {e}\n")
                log.write(traceback.format_exc(limit=3) + "\n")
                log.flush()

            counts[status] += 1
            elapsed = time.time() - start
            eta = elapsed / i * (total - i)
            print(f"[{i}/{total}] {status:8s} {f.name}  (осталось ~{eta / 60:.1f} мин)")
            app.processEvents()

    try:
        window.vtk_widget.Finalize()
    except Exception:
        pass
    window.close()

    print("\nГотово:", counts)
    if counts["failed"]:
        print(f"Ошибки записаны в {log_path}")


if __name__ == "__main__":
    main()
