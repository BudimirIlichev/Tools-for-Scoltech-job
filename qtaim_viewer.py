#!/usr/bin/env python3
"""
qtaim_viewer.py -- интерактивный 3D-просмотр молекулярного графа QTAIM + IQA
из лог-файла StudAIM (например, Au12Pd8_def2tzvp_m3.log).

Рисует: атомы (NCP), связевые пути/BCP, кольцевые (RCP) и клеточные (CCP) точки.
Подписи на связях по умолчанию -- попарные IQA-энергии E_int(A,B) в ккал/моль.
Пары без связевого пути рисуются серым пунктиром (если |E_int| >= порога).

Использование:
    python qtaim_viewer.py file.log
    python qtaim_viewer.py file.log --scheme SM              # схема xc: KS | SCALED | SM | LOCAL
    python qtaim_viewer.py file.log --nb-threshold 10        # порог для несвязанных пар, ккал/моль
    python qtaim_viewer.py file.log --no-nonbonded           # скрыть несвязанные пары
    python qtaim_viewer.py file.log --label rho              # подписи BCP: E | rho | lap | G | V | H | ellip | none
    python qtaim_viewer.py file.log --charges both           # заряды QTAIM: label | color | both | none
    python qtaim_viewer.py file.log --no-rcp --no-ccp
    python qtaim_viewer.py file.log --html graph.html        # интерактивный HTML (нужен plotly)
    python qtaim_viewer.py file.log --save graph.png

Управление в окне matplotlib: левая кнопка -- вращение, правая -- масштаб.
Зависимости: numpy, matplotlib (и plotly для --html).

Замечание: в логе нет координат BCP, поэтому точки и подписи ставятся на середину линии A--B.
"""
import argparse
import re
import sys

import numpy as np

NUM = r'[-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?'
ELEM_COLOR = {'Au': '#d4a017', 'Pd': '#2e9e2e', 'Pt': '#7f7f9f', 'Ag': '#b0b0b0',
              'Cu': '#b87333', 'Ni': '#50d050', 'Rh': '#e05080', 'Ir': '#2060a0'}
DEFAULT_COLOR = '#808080'
BCP_FIELDS = ['rho', 'lap', 'l1', 'l2', 'l3', 'ellip', 'G', 'V', 'H', 'd', 'BPL']


def f(x):
    return float(x.replace('D', 'E').replace('d', 'e'))


def parse_log(path):
    """Возвращает (atoms, bcps, rcps, ccps, iqa, charges).
    charges: {idx: q} -- QTAIM-заряды атомов (элементарные заряды).
    iqa: {схема: {(a, b): E_int в ккал/моль}}, a < b."""
    atoms, bcps, rcps, ccps, iqa, charges = {}, [], [], [], {}, {}
    re_ncp = re.compile(r'^\s*\d+\s+(?:NCP|NNA)\s+([A-Za-z]+)(\d+)\s+(%s)\s+(%s)\s+(%s)' % ((NUM,) * 3))
    re_bcp = re.compile(r'^\s*\d+\s+([A-Za-z]+)(\d+)\s+([A-Za-z]+)(\d+)\s+' + r'\s+'.join(['(%s)' % NUM] * len(BCP_FIELDS)))
    re_cp = re.compile(r'^\s*\d+\s+(RCP|CCP)\s+(%s)\s+(%s)\s+(%s)' % ((NUM,) * 3))
    re_scheme = re.compile(r'--- xc scheme "([^"]+)"')
    re_pair = re.compile(r'^\s*[A-Za-z]+(\d+)\s+[A-Za-z]+(\d+)\s+(%s)\s+(%s)\s+(%s)\s+(%s)\s*$' % ((NUM,) * 4))

    re_basin = re.compile(r'^\s*\d+\s+[A-Za-z]+(\d+)\s+(%s)\s+(%s)\s+(%s)\s+(%s)\s+(%s)\s+(%s)\s+\d+\s*$' % ((NUM,) * 6))

    scheme, in_pairs = None, False
    with open(path, errors='replace') as fh:
        for line in fh:
            m = re_scheme.search(line)
            if m:
                scheme, in_pairs = m.group(1), False
                iqa[scheme] = {}
                continue
            if scheme and 'E_int kcal/mol' in line:
                in_pairs = True
                continue
            if in_pairs:
                m = re_pair.match(line)
                if m:
                    a, b = int(m.group(1)), int(m.group(2))
                    iqa[scheme][(min(a, b), max(a, b))] = f(m.group(6))
                    continue
                if 'sum E_self' in line:
                    in_pairs = False
                continue
            m = re_basin.match(line)
            if m:
                charges.setdefault(int(m.group(1)), f(m.group(3)))
                continue
            m = re_ncp.match(line)
            if m:
                atoms[int(m.group(2))] = (m.group(1), np.array([f(m.group(3)), f(m.group(4)), f(m.group(5))]))
                continue
            m = re_bcp.match(line)
            if m:
                d = {'a': int(m.group(2)), 'b': int(m.group(4))}
                for k, v in zip(BCP_FIELDS, m.groups()[4:]):
                    d[k] = f(v)
                bcps.append(d)
                continue
            m = re_cp.match(line)
            if m:
                (rcps if m.group(1) == 'RCP' else ccps).append([f(m.group(2)), f(m.group(3)), f(m.group(4))])
    if not atoms:
        sys.exit('Не найдено ни одного ядерного аттрактора (NCP) -- это лог StudAIM с топологией?')
    return atoms, bcps, np.array(rcps).reshape(-1, 3), np.array(ccps).reshape(-1, 3), iqa, charges


def pick_energies(iqa, scheme, label):
    """Выбирает словарь энергий; возвращает {} если не нужен/нет."""
    if label != 'E':
        return {}
    if not iqa:
        print('ВНИМАНИЕ: в логе нет IQA-энергий E_int, подписи энергий недоступны (используйте --label rho).')
        return {}
    if scheme not in iqa:
        sys.exit(f'Схема "{scheme}" не найдена. Доступны: {", ".join(iqa)}')
    return iqa[scheme]


def bcp_text(b, key, energies):
    if key == 'none':
        return ''
    if key == 'E':
        e = energies.get((min(b['a'], b['b']), max(b['a'], b['b'])))
        return '' if e is None else f'{e:.1f}'
    v = b[key]
    return f'{v * 1000:.1f}' if key == 'rho' else (f'{v:.3f}' if key == 'ellip' else f'{v:.4f}')


def label_title(key, scheme):
    return {'E': f'E_int, ккал/моль, схема {scheme}', 'rho': 'rho*1e3, a.u.', 'lap': 'lap(rho), a.u.',
            'G': 'G, a.u.', 'V': 'V, a.u.', 'H': 'H, a.u.', 'ellip': 'ellipticity'}.get(key, '')


def nonbonded_pairs(atoms, bcps, energies, thr):
    bonded = {(min(b['a'], b['b']), max(b['a'], b['b'])) for b in bcps}
    return [(p, e) for p, e in energies.items() if p not in bonded and abs(e) >= thr
            and p[0] in atoms and p[1] in atoms]


def draw_matplotlib(atoms, bcps, rcps, ccps, energies, charges, args):
    import matplotlib
    if args.save and not args.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    c = np.mean([p for _, p in atoms.values()], axis=0)
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')

    for b in bcps:
        pa, pb = atoms[b['a']][1] - c, atoms[b['b']][1] - c
        ax.plot(*zip(pa, pb), color='k', lw=1)
        mid = (pa + pb) / 2
        ax.scatter(*mid, s=10, color='#00c000', zorder=5)
        t = bcp_text(b, args.label, energies)
        if t:
            ax.text(*mid, t, fontsize=args.label_size, color='#2a5bd7')

    if energies and not args.no_nonbonded:
        for (a, b), e in nonbonded_pairs(atoms, bcps, energies, args.nb_threshold):
            pa, pb = atoms[a][1] - c, atoms[b][1] - c
            ax.plot(*zip(pa, pb), color='gray', lw=0.8, ls='--')
            ax.text(*((pa + pb) / 2), f'{e:.1f}', fontsize=args.label_size, color='dimgray')

    use_q = bool(charges) and args.charges in ('color', 'both')
    lab_q = bool(charges) and args.charges in ('label', 'both')
    if use_q:
        from matplotlib import cm, colors
        qmax = max(abs(q) for q in charges.values()) or 1.0
        norm = colors.Normalize(vmin=-qmax, vmax=qmax)
        cmap = matplotlib.colormaps['RdBu']  # красный = отрицательный, синий = положительный
    for i, (s, p) in atoms.items():
        p = p - c
        fc = cmap(norm(charges[i])) if use_q and i in charges else ELEM_COLOR.get(s, DEFAULT_COLOR)
        ax.scatter(*p, s=args.atom_size, color=fc, edgecolor='k', depthshade=False, zorder=10)
        txt = f'  {s}{i}'
        if lab_q and i in charges:
            txt += f'\n  {charges[i]:+.3f}'
        ax.text(*p, txt, fontsize=8, zorder=11)
    if use_q:
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.08, label='заряд QTAIM q(A), e')

    if not args.no_rcp and len(rcps):
        ax.scatter(*(rcps - c).T, marker='s', s=12, color='#ffc000', label='RCP')
    if not args.no_ccp and len(ccps):
        ax.scatter(*(ccps - c).T, marker='^', s=18, color='magenta', label='CCP')
    if not use_q:
        for s in sorted({s for s, _ in atoms.values()}):
            ax.scatter([], [], s=120, color=ELEM_COLOR.get(s, DEFAULT_COLOR), edgecolor='k', label=s)
    lt = label_title(args.label, args.scheme)
    ax.scatter([], [], s=10, color='#00c000', label='BCP' + (f' ({lt})' if lt else ''))
    if energies and not args.no_nonbonded:
        ax.plot([], [], color='gray', ls='--', label=f'пары без BCP (|E| >= {args.nb_threshold:g})')

    ax.set_xlabel('x, bohr'); ax.set_ylabel('y, bohr'); ax.set_zlabel('z, bohr')
    ax.set_box_aspect((1, 1, 1))
    ax.legend(loc='upper left', fontsize=9)
    ax.set_title(args.title or args.logfile)
    ax.view_init(elev=args.elev, azim=args.azim)
    plt.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=200)
        print('Сохранено:', args.save)
    if args.show or not args.save:
        plt.show()


def draw_plotly(atoms, bcps, rcps, ccps, energies, charges, args):
    try:
        import plotly.graph_objects as go
    except ImportError:
        sys.exit('Для --html нужен plotly:  pip install plotly')
    c = np.mean([p for _, p in atoms.values()], axis=0)
    fig = go.Figure()

    xs, ys, zs, mids, hover, texts = [], [], [], [], [], []
    for b in bcps:
        pa, pb = atoms[b['a']][1] - c, atoms[b['b']][1] - c
        xs += [pa[0], pb[0], None]; ys += [pa[1], pb[1], None]; zs += [pa[2], pb[2], None]
        mids.append((pa + pb) / 2)
        e = energies.get((min(b['a'], b['b']), max(b['a'], b['b'])))
        hover.append(f"{atoms[b['a']][0]}{b['a']}-{atoms[b['b']][0]}{b['b']}<br>"
                     + (f"E_int={e:.2f} ккал/моль<br>" if e is not None else '')
                     + f"rho={b['rho']:.5f}<br>lap={b['lap']:.5f}<br>V={b['V']:.5f}<br>H={b['H']:.5f}")
        texts.append(bcp_text(b, args.label, energies))
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', line=dict(color='black', width=3),
                               name='bond paths', hoverinfo='skip'))
    mids = np.array(mids)
    fig.add_trace(go.Scatter3d(x=mids[:, 0], y=mids[:, 1], z=mids[:, 2], mode='markers+text',
                               marker=dict(size=3, color='#00c000'), name='BCP',
                               text=texts, textfont=dict(size=9, color='#2a5bd7'),
                               hovertext=hover, hoverinfo='text'))
    if energies and not args.no_nonbonded:
        nx, ny, nz, mm, tt = [], [], [], [], []
        for (a, b), e in nonbonded_pairs(atoms, bcps, energies, args.nb_threshold):
            pa, pb = atoms[a][1] - c, atoms[b][1] - c
            nx += [pa[0], pb[0], None]; ny += [pa[1], pb[1], None]; nz += [pa[2], pb[2], None]
            mm.append((pa + pb) / 2); tt.append(f'{e:.1f}')
        if mm:
            mm = np.array(mm)
            fig.add_trace(go.Scatter3d(x=nx, y=ny, z=nz, mode='lines', name='пары без BCP',
                                       line=dict(color='gray', width=2, dash='dash'), hoverinfo='skip'))
            fig.add_trace(go.Scatter3d(x=mm[:, 0], y=mm[:, 1], z=mm[:, 2], mode='text', text=tt,
                                       textfont=dict(size=9, color='dimgray'), name='E_int пар без BCP',
                                       hoverinfo='skip'))
    use_q = bool(charges) and args.charges in ('color', 'both')
    lab_q = bool(charges) and args.charges in ('label', 'both')

    def atom_text(i, s):
        return f'{s}{i}' + (f' {charges[i]:+.3f}' if lab_q and i in charges else '')

    if use_q:
        ids = list(atoms)
        P = np.array([atoms[i][1] - c for i in ids])
        qs = [charges.get(i, 0.0) for i in ids]
        qmax = max(abs(q) for q in qs) or 1.0
        fig.add_trace(go.Scatter3d(
            x=P[:, 0], y=P[:, 1], z=P[:, 2], mode='markers+text', name='атомы',
            text=[atom_text(i, atoms[i][0]) for i in ids], textposition='top center',
            hovertext=[f'{atoms[i][0]}{i}<br>q = {charges.get(i, float("nan")):+.4f} e' for i in ids], hoverinfo='text',
            marker=dict(size=10, color=qs, colorscale='RdBu', cmin=-qmax, cmax=qmax,
                        colorbar=dict(title='q(A), e'), line=dict(color='black', width=1))))
    else:
        for s in sorted({s for s, _ in atoms.values()}):
            ids = [i for i, (e, _) in atoms.items() if e == s]
            P = np.array([atoms[i][1] - c for i in ids])
            fig.add_trace(go.Scatter3d(
                x=P[:, 0], y=P[:, 1], z=P[:, 2], mode='markers+text', name=s,
                text=[atom_text(i, s) for i in ids], textposition='top center',
                marker=dict(size=10, color=ELEM_COLOR.get(s, DEFAULT_COLOR), line=dict(color='black', width=1))))
    if not args.no_rcp and len(rcps):
        R = rcps - c
        fig.add_trace(go.Scatter3d(x=R[:, 0], y=R[:, 1], z=R[:, 2], mode='markers', name='RCP',
                                   marker=dict(size=3, symbol='square', color='#ffc000')))
    if not args.no_ccp and len(ccps):
        C = ccps - c
        fig.add_trace(go.Scatter3d(x=C[:, 0], y=C[:, 1], z=C[:, 2], mode='markers', name='CCP',
                                   marker=dict(size=3, symbol='diamond', color='magenta')))
    fig.update_layout(title=args.title or f'{args.logfile} ({label_title(args.label, args.scheme)})',
                      scene=dict(xaxis_title='x, bohr', yaxis_title='y, bohr', zaxis_title='z, bohr',
                                 aspectmode='data'))
    fig.write_html(args.html, include_plotlyjs='cdn')
    print('Сохранено:', args.html, '(откройте в браузере)')


def main():
    ap = argparse.ArgumentParser(description='Интерактивный просмотр молекулярного графа QTAIM/IQA из лога StudAIM')
    ap.add_argument('logfile')
    ap.add_argument('--label', default='E', choices=['E', 'rho', 'lap', 'G', 'V', 'H', 'ellip', 'none'],
                    help='что подписывать у BCP (по умолчанию E = IQA E_int, ккал/моль)')
    ap.add_argument('--scheme', default='KS', help='схема xc для E_int: KS | SCALED | SM | LOCAL (по умолчанию KS)')
    ap.add_argument('--nb-threshold', type=float, default=5.0,
                    help='показывать пары без BCP с |E_int| >= порога, ккал/моль (по умолчанию 5)')
    ap.add_argument('--no-nonbonded', action='store_true', help='не рисовать пары без BCP')
    ap.add_argument('--charges', default='none', choices=['none', 'label', 'color', 'both'],
                    help='заряды QTAIM q(A): подписать у атомов (label), раскрасить атомы (color: красный -, синий +) или оба (both)')
    ap.add_argument('--label-size', type=float, default=6)
    ap.add_argument('--atom-size', type=float, default=260)
    ap.add_argument('--no-rcp', action='store_true')
    ap.add_argument('--no-ccp', action='store_true')
    ap.add_argument('--elev', type=float, default=35)
    ap.add_argument('--azim', type=float, default=-50)
    ap.add_argument('--title', default=None)
    ap.add_argument('--save', metavar='PNG')
    ap.add_argument('--show', action='store_true', help='открыть окно даже при --save')
    ap.add_argument('--html', metavar='FILE')
    args = ap.parse_args()

    atoms, bcps, rcps, ccps, iqa, charges = parse_log(args.logfile)
    energies = pick_energies(iqa, args.scheme, args.label)
    if args.charges != 'none':
        if not charges:
            print('ВНИМАНИЕ: в логе не найдена таблица зарядов q(A).')
        else:
            print('Заряды QTAIM q(A):')
            for i, (sym, _) in atoms.items():
                print(f'  {sym}{i:<3d} {charges.get(i, float("nan")):+.4f}')
            print(f'  сумма = {sum(charges.values()):+.4f}')
    print(f'Атомов: {len(atoms)}, BCP: {len(bcps)}, RCP: {len(rcps)}, CCP: {len(ccps)}, схемы IQA: {", ".join(iqa) or "нет"}')

    if args.html:
        draw_plotly(atoms, bcps, rcps, ccps, energies, charges, args)
    if not args.html or args.save or args.show:
        draw_matplotlib(atoms, bcps, rcps, ccps, energies, charges, args)


if __name__ == '__main__':
    main()
