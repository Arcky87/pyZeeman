#!/usr/bin/env python3
"""
thar_auto_calibration.py - Модуль автоматической калибровки ThAr спектров

Выполняет:
1. Чтение ссылок на ThAr из FITS заголовков научных кадров (THAR_REF)
2. Извлечение спектров ThAr по трассировке
3. Интерактивную калибровку первого ThAr (reference)
4. Автоматическую калибровку остальных ThAr

Автор: pyZeeman pipeline
Дата: 2025-10-17
"""

import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from astropy.io import fits

# Импорты из существующих модулей
from extract_order_spectrum import extract_order_summed, load_trace_data
from thar_calibration import (
    find_and_plot_lines,
    interactive_wavelength_calibration,
    find_nearest_line,
    find_unambiguous_atlas_line,
    find_peaks_for_order,
    plot_extracted_spectrum,
    fit_dispersion_poly,
    match_peaks
)
from visualize_trace import *

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# РАБОТА С FITS ЗАГОЛОВКАМИ
# =============================================================================
def get_thar_reference(science_file: Path, keyword: str = 'THAR_REF') -> Optional[str]:
    """
    Читает имя ThAr файла из FITS заголовка научного кадра
    
    Parameters:
    -----------
    science_file : Path
        Путь к научному FITS файлу
    keyword : str
        Ключевое слово в заголовке
    
    Returns:
    --------
    str or None : Имя ThAr файла или None
    """
    try:
        with fits.open(science_file) as hdul:
            thar_ref = hdul[0].header.get(keyword, None)
            
            if thar_ref and thar_ref != 'NONE':
                return thar_ref
            else:
                return None
    except Exception as e:
        logger.error(f"Ошибка чтения {science_file}: {e}")
        return None

def collect_unique_thars(science_files: List[Path], 
                        raw_dir: Path,
                        keyword: str = 'THAR_REF') -> List[Path]:
    """
    Собирает уникальные ThAr файлы из заголовков научных кадров
    
    Parameters:
    -----------
    science_files : List[Path]
        Список научных FITS файлов
    raw_dir : Path
        Директория с сырыми данными (где лежат ThAr)
    keyword : str
        Ключевое слово в заголовке
    
    Returns:
    --------
    List[Path] : Список уникальных путей к ThAr файлам
    """
    thar_names = set()
    
    for science_file in science_files:
        thar_ref = get_thar_reference(science_file, keyword)
        if thar_ref:
            thar_names.add(thar_ref)
    
    # Преобразуем в полные пути
    thar_files = [raw_dir / name for name in sorted(thar_names)]
    
    logger.info(f"Найдено уникальных ThAr: {len(thar_files)}")
    for thar_file in thar_files:
        logger.info(f"  - {thar_file.name}")
    
    return thar_files

# =============================================================================
# ЗАГРУЗКА АТЛАСА
# =============================================================================
def load_thar_atlas(atlas_file: Path = Path('thar.dat')) -> np.ndarray:
    """Загружает атлас линий ThAr"""
    try:
        atlas_lines = np.loadtxt(atlas_file)
        logger.info(f"Загружен атлас: {len(atlas_lines)} линий из {atlas_file}")
        return atlas_lines
    except Exception as e:
        logger.error(f"Ошибка загрузки атласа {atlas_file}: {e}")
        return np.array([])


# =============================================================================
# КАЛИБРОВКА
# =============================================================================
def augment_slice_with_atlas(
    marks: list,
    all_peaks: np.ndarray,
    atlas_lines: np.ndarray,
    poly_degree: int,
    wavelength_tolerance: float = 0.25,
    manual_tol_px: float = 1.0,
    manual_weight: float = 20.0,
) -> Optional[dict]:
    """
    Достраивает ручные отметки среза атласными линиями для ВСЕХ найденных пиков.

    1. Фит по ручным точкам → начальная модель.
    2. Классификация: пики, уже покрытые ручными отметками, против кандидатов.
    3. Для кандидатов: predict λ → однозначный поиск в атласе (find_unambiguous_atlas_line)
       с допуском |Δ| ≤ wavelength_tolerance (по умолчанию 0.25 Å).
    4. Финальный робастный взвешенный перефит (fit_dispersion_poly):
       ручные узлы получают вес manual_weight (20.0) и не отсекаются,
       атласные кандидаты получают вес 1.0 и проходят многопроходный sigma-clipping.
    """
    if len(marks) < poly_degree + 1:
        return None

    manual_px = np.array([p for p, _ in marks], dtype=float)
    manual_wl = np.array([w for _, w in marks], dtype=float)
    srt = np.argsort(manual_px)
    manual_px, manual_wl = manual_px[srt], manual_wl[srt]

    # Начальная модель только по ручным точкам
    initial_model = fit_dispersion_poly(
        manual_px.tolist(), manual_wl.tolist(), poly_degree)
    rms_initial = float(np.sqrt(np.mean((manual_wl - initial_model(manual_px)) ** 2)))

    all_peaks = np.asarray(all_peaks, dtype=float)
    already = np.zeros(len(all_peaks), dtype=bool)
    for p in manual_px:
        already |= (np.abs(all_peaks - p) <= manual_tol_px)
    candidates = all_peaks[~already]

    # Ищем линии в атласе
    aug_px, aug_wl = [], []
    if len(candidates) > 0:
        predicted = initial_model(candidates)
        for px, lam_pred in zip(candidates, predicted):
            la = find_unambiguous_atlas_line(
                float(lam_pred), atlas_lines, max_dist=wavelength_tolerance, min_separation=0.10)
            if la is None:
                continue
            aug_px.append(float(px))
            aug_wl.append(float(la))

    if aug_px:
        all_px = np.concatenate([manual_px, np.array(aug_px, dtype=float)])
        all_wl = np.concatenate([manual_wl, np.array(aug_wl, dtype=float)])
        weights = np.concatenate([
            np.full(len(manual_px), manual_weight, dtype=float),
            np.ones(len(aug_px), dtype=float),
        ])
    else:
        all_px, all_wl = manual_px.copy(), manual_wl.copy()
        weights = np.full(len(manual_px), manual_weight, dtype=float)

    srt = np.argsort(all_px)
    all_px, all_wl, weights = all_px[srt], all_wl[srt], weights[srt]

    # Робастный фит с весами и сохранением маски прошедших фильтрацию точек
    final_model, kept_mask = fit_dispersion_poly(
        all_px.tolist(),
        all_wl.tolist(),
        poly_degree,
        weights=weights,
        niter=5,
        sigclip=2.5,
        max_residual=max(wavelength_tolerance, 0.20),
        return_mask=True,
    )

    clean_px = all_px[kept_mask]
    clean_wl = all_wl[kept_mask]

    rms_all = float(np.sqrt(np.mean((clean_wl - final_model(clean_px)) ** 2)))
    rms_manual = float(np.sqrt(np.mean((manual_wl - final_model(manual_px)) ** 2)))

    n_aug_kept = int(np.sum(kept_mask & (weights < manual_weight)))

    return {
        'calib_points': {str(float(p)): float(w) for p, w in zip(clean_px, clean_wl)},
        'model': final_model,
        'rms': rms_all,
        'rms_manual': rms_manual,
        'rms_initial': rms_initial,
        'n_manual': len(marks),
        'n_augmented': n_aug_kept,
        'n_total': len(clean_px),
    }


def visualize_solutions_lambda_delta(
    solution: dict,
    output_file: Path,
    block: bool = True,
) -> bool:
    """
    Второй плот после интерактивного отождествления: 14 субплотов в (λ_ref, Δλ) (2 по 7).

    Для каждого среза:
      X: λ по reference-модели (ref_model(x) для сетки пикселей x)
      Y: Δλ = slice_model(x) − ref_model(x)
    Точки — калибровочные (ручные + атласные), кривая — полином среза.
    """
    import matplotlib.pyplot as plt

    slices = solution.get('slices', {})
    if not slices:
        logger.error("visualize: пустое решение")
        return False
    ref_order = solution.get('reference_order', 0)
    if str(ref_order) not in slices:
        logger.error(f"visualize: reference_order={ref_order} отсутствует в slices")
        return False

    ref_model = np.poly1d(slices[str(ref_order)]['model'])

    all_px = [float(k) for s in slices.values() for k in s.get('calib_points', {})]
    if not all_px:
        logger.error("visualize: нет calib_points")
        return False
    x_grid = np.linspace(min(all_px), max(all_px), 400)
    lam_ref_grid = ref_model(x_grid)

    orders = sorted(int(k) for k in slices.keys())
    n = len(orders)
    ncols = 2 if n > 7 else 1
    nrows = (n + ncols - 1) // ncols

    fig, grid = plt.subplots(
        nrows, ncols,
        figsize=(8 * ncols, 1.8 * nrows),
        sharex='col', squeeze=False,
    )

    quality_colors = {'excellent': 'green', 'good': 'blue',
                      'warning': 'orange', 'critical': 'red'}

    for i, order in enumerate(orders):
        r, c = i % nrows, i // nrows
        ax = grid[r, c]
        sdata = slices[str(order)]
        smodel = np.poly1d(sdata['model'])
        color = quality_colors.get(sdata.get('quality', 'good'), 'gray')

        delta_curve = smodel(x_grid) - lam_ref_grid

        if order == ref_order:
            ax.plot(lam_ref_grid, delta_curve, 'k--', lw=1, alpha=0.6)
        else:
            ax.plot(lam_ref_grid, delta_curve, color=color, lw=1.5)

        pts = sdata.get('calib_points', {})
        if pts:
            px_arr = np.array([float(k) for k in pts.keys()])
            wl_arr = np.array([float(v) for v in pts.values()])
            lam_pts = ref_model(px_arr)
            delta_pts = wl_arr - lam_pts
            ax.scatter(lam_pts, delta_pts, s=18, color=color, alpha=0.75,
                       edgecolor='black', linewidth=0.3, zorder=5)

        ax.axhline(0, color='gray', ls=':', lw=0.5, alpha=0.5)

        title = f"Срез {order}" + (" (REF)" if order == ref_order else "")
        title += f" | RMS={sdata['rms_angstrom']:.4f} Å"
        if 'n_manual' in sdata:
            title += f" | {sdata['n_manual']}+{sdata.get('n_augmented', 0)}"
        title += f" | {sdata.get('quality', '?')}"
        ax.text(0.02, 0.92, title, transform=ax.transAxes, fontsize=8, va='top',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.2))
        ax.set_ylabel('Δλ, Å', fontsize=8)
        ax.grid(True, alpha=0.3, ls=':')
        ax.tick_params(labelsize=7)

    for i in range(n, nrows * ncols):
        r, c = i % nrows, i // nrows
        grid[r, c].set_visible(False)

    for c in range(ncols):
        grid[nrows - 1, c].set_xlabel('λ_ref, Å', fontsize=10)

    cur_deg = solution.get('poly_degree', solution.get('model_degree', '?'))
    fig.suptitle(
        f"Сдвиги решений срезов относительно среза {ref_order}: "
        f"{solution.get('thar_file', '')} | Степень полинома: {cur_deg}",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    logger.info(f"✓ Визуализация решений: {output_file}")

    plt.show(block=block)
    return True

def calibrate_all_slices_interactive(
    thar_file: Path,
    trace_file: Path,
    atlas_file: Path = Path('thar.dat'),
    reference_order: int = 4,
    poly_degree: int = 4,
    peak_params: dict = None,
    search_window_px: float = 5.0,
    gamma: float = 0.4,
    orders: list = None,
    rms_excellent: float = 0.03,
    rms_good: float = 0.09,
    rms_warning: float = 0.25,
    wavelength_tolerance: float = 0.5,
    validate_atlas: bool = True,
    save_visualization: bool = True,
    visualization_path: Optional[Path] = None,
) -> Optional[dict]:
    """
    Интерактивная калибровка ВСЕХ 14 срезов одновременно.

    Субплоты разбиты на 2 столбца по 7 срезов (верхний и нижний лучи).
    Клик по пику в одном срезе находит ту же линию в остальных
    (окно ±search_window_px << distance_pixels=10 → сосед не перепутается).
    """
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, TextBox

    logger.info("=" * 80)
    logger.info(f"ИНТЕРАКТИВНАЯ КАЛИБРОВКА ВСЕХ СРЕЗОВ: {thar_file.name}")
    logger.info("=" * 80)

    with fits.open(thar_file) as hdul:
        thar_data = np.maximum(hdul[0].data, 1e-6)
    trace_data = load_trace_data(trace_file)
    if trace_data is None:
        return None
    atlas_lines = load_thar_atlas(atlas_file)
    if len(atlas_lines) == 0:
        return None

    if peak_params is None:
        peak_params = {'prominence_sigma': 15.0,
                       'width_range': (1.8, 3.5),
                       'distance_pixels': 10}
    if orders is None:
        orders = list(range(1, 15))

    x_by_order, flux_by_order, peaks_by_order = {}, {}, {}
    for o in orders:
        x, flux = extract_order_summed(thar_data, trace_data, o)
        if x is None:
            logger.warning(f"  Срез {o}: извлечь не удалось, пропуск")
            continue
        x_by_order[o] = x
        flux_by_order[o] = flux
        peaks_by_order[o] = np.asarray(
            find_peaks_for_order(x, flux, peak_params), dtype=float)
        logger.info(f"  Срез {o}: {len(peaks_by_order[o])} пиков")

    active_orders = sorted(x_by_order.keys())
    n = len(active_orders)
    if n == 0:
        return None

    current_poly_degree = poly_degree
    marks_storage = {o: [] for o in active_orders}

    while True:
        ncols = 2 if n > 7 else 1
        nrows = (n + ncols - 1) // ncols
        fig, grid = plt.subplots(nrows, ncols, figsize=(18, 1.15 * nrows),
                                 sharex=True, squeeze=False)
        fig.canvas.manager.set_window_title(
            f"pyZeeman - Интерактивная калибровка {thar_file.name} (степень={current_poly_degree})"
        )

        axes_list = []
        for i, o in enumerate(active_orders):
            r, c = i % nrows, i // nrows
            axes_list.append(grid[r, c])
        for i in range(n, nrows * ncols):
            r, c = i % nrows, i // nrows
            grid[r, c].set_visible(False)

        lines = []
        for ax, o in zip(axes_list, active_orders):
            beam = "U" if o <= 7 else "L"
            color = "#1f77b4" if beam == "U" else "#2ca02c"
            y = np.clip(flux_by_order[o], 0, None) ** gamma
            ln, = ax.plot(x_by_order[o], y, lw=0.4, color=color)
            lines.append(ln)
            ax.set_ylabel(f"С{o} ({beam})", fontsize=7)
            ax.tick_params(labelsize=5)
            ax.grid(True, alpha=0.25, linestyle=':')

        tb_lam = TextBox(fig.add_axes((0.08, 0.01, 0.10, 0.03)), "λ, Å ")
        tb_gam = TextBox(fig.add_axes((0.22, 0.01, 0.05, 0.03)), "γ ",
                         initial=f"{gamma:.2g}")
        btn_done = Button(fig.add_axes((0.85, 0.01, 0.08, 0.03)), "Готово")
        status = fig.text(0.05, 0.055, "", fontsize=9)

        state = {
            "marks": {o: list(marks_storage[o]) for o in active_orders},
            "pending": None,
            "gamma": gamma,
            "solution": None,
            "rejected": None,
        }
        art = {"marks": [], "pending": []}
        def say(msg):
            status.set_text(msg)
            print(msg)
            fig.canvas.draw_idle()
    
        def find_peaks_near(px_expected, order):
            peaks = peaks_by_order[order]
            if peaks.size == 0:
                return None
            i = int(np.argmin(np.abs(peaks - px_expected)))
            return float(peaks[i]) if abs(peaks[i] - px_expected) <= search_window_px else None
    
        def draw_marks():
            for a in art["marks"]:
                a.remove()
            art["marks"] = []
            for ax, o in zip(axes_list, active_orders):
                ymax = ax.get_ylim()[1] or 1.0
                for px, wl in state["marks"][o]:
                    art["marks"].append(ax.axvline(px, color="r", lw=0.6))
                    art["marks"].append(
                        ax.text(px, ymax * 0.85, f"{wl:.4f}", rotation=90,
                                fontsize=5, va="top", color="r"))
            fig.canvas.draw_idle()
    
        def draw_pending():
            for a in art["pending"]:
                a.remove()
            art["pending"] = []
            if state["pending"] is not None:
                for ax, o in zip(axes_list, active_orders):
                    if o in state["pending"]["pos"]:
                        px = state["pending"]["pos"][o]
                        art["pending"].append(ax.axvline(px, color="orange",
                                                         lw=1.1, ls="--"))
            fig.canvas.draw_idle()
    
        def on_click(ev):
            if ev.inaxes not in axes_list or ev.xdata is None:
                return
            tb = fig.canvas.toolbar
            if tb is not None and getattr(tb, "mode", ""):
                return
            src_order = active_orders[axes_list.index(ev.inaxes)]
    
            if ev.button == 1:
                px = find_peaks_near(ev.xdata, src_order)
                if px is None:
                    say(f"нет пика вблизи x={ev.xdata:.1f} в срезе {src_order}")
                    return
                positions = {}
                for o in active_orders:
                    p = find_peaks_near(px, o)
                    if p is not None:
                        positions[o] = p
                state["pending"] = {"src": src_order, "pos": positions}
                state["rejected"] = None
                say(f"выбрано в срезе {src_order}; найдено в "
                    f"{len(positions)}/{n} срезах — введите λ")
                draw_pending()
    
            elif ev.button == 3:
                marks = state["marks"][src_order]
                if not marks:
                    return
                i = int(np.argmin([abs(p - ev.xdata) for p, _ in marks]))
                wl = marks.pop(i)[1]
                say(f"удалено λ={wl:.4f} из среза {src_order}")
                draw_marks()
    
        busy = {"clear": False}
    
        def clear_lambda():
            busy["clear"] = True
            tb_lam.set_val("")
            busy["clear"] = False
            tb_lam.stop_typing()
        def on_lambda(text):
            if busy["clear"]:
                return
            if state["pending"] is None:
                if text.strip():
                    say("сначала кликните по пику")
                return
            if not text.strip():
                state["pending"] = None
                state["rejected"] = None
                clear_lambda()
                draw_pending()
                say("выбор отменён")
                return
            try:
                wl = float(text.strip().replace(",", "."))
            except ValueError:
                clear_lambda()
                state["rejected"] = None
                say(f"не число: {text!r}")
                return
            if not 1000.0 < wl < 30000.0:
                clear_lambda()
                state["rejected"] = None
                say(f"λ={wl} вне 1000–30000 Å")
                return
    
            src = state["pending"]["src"]
            src_px = state["pending"]["pos"][src]
    
            if any(abs(p - src_px) < 1.0 for p, _ in state["marks"][src]):
                clear_lambda()
                state["rejected"] = None
                say(f"эта линия уже отмечена в срезе {src}")
                return
    
            forced = False
            if validate_atlas:
                la = find_nearest_line(wl, atlas_lines)
                delta = abs(la - wl) if la is not None else None
                ok = (la is not None) and (delta <= wavelength_tolerance)
    
                if not ok:
                    rej = state["rejected"]
                    repeat = (
                        rej is not None
                        and abs(rej["wl"] - wl) < 1e-6
                        and abs(rej["px"] - src_px) < 1e-6
                    )
                    if not repeat:
                        state["rejected"] = {"wl": wl, "px": src_px}
                        if la is not None:
                            say(f"⚠ λ={wl:.4f} нет в атласе. Ближайшая: {la:.4f} "
                                f"(Δ={delta:.4f} Å > {wavelength_tolerance}). "
                                f"Enter ещё раз — принудительно; пусто — отмена")
                        else:
                            say(f"⚠ λ={wl:.4f} вне диапазона атласа. "
                                f"Enter ещё раз — принудительно; пусто — отмена")
                        return
                    forced = True
                    logger.info(f"forced accept: λ={wl:.4f}")
    
            n_added = 0
            for o, px in state["pending"]["pos"].items():
                state["marks"][o].append((px, wl))
                n_added += 1
            clear_lambda()
            state["pending"] = None
            state["rejected"] = None
            draw_marks()
            draw_pending()
            total = sum(len(m) for m in state["marks"].values())
            prefix = "⚠ принудительно " if forced else ""
            say(f"{prefix}λ={wl:.4f} → {n_added} срезов | всего точек {total}")
    
        def on_gamma(text):
            tb_gam.stop_typing()
            try:
                g = float(text.strip().replace(",", "."))
            except ValueError:
                tb_gam.set_val(f"{state['gamma']:.2g}")
                return
            if g <= 0:
                tb_gam.set_val(f"{state['gamma']:.2g}")
                return
            state["gamma"] = g
            for o, ln in zip(active_orders, lines):
                ln.set_ydata(np.clip(flux_by_order[o], 0, None) ** g)
            for ax in axes_list:
                ax.relim()
                ax.autoscale_view(scalex=False)
            draw_marks()
            draw_pending()
            say(f"γ={g:.2g}")
        def build_solution(deg=None):
            if deg is None:
                deg = current_poly_degree
            slices = {}
            for o in active_orders:
                aug = augment_slice_with_atlas(
                    marks=state["marks"][o],
                    all_peaks=peaks_by_order[o],
                    atlas_lines=atlas_lines,
                    poly_degree=deg,
                    wavelength_tolerance=wavelength_tolerance,
                )
                if aug is None:
                    logger.warning(
                        f"  Срез {o}: {len(state['marks'][o])} ручных точек "
                        f"< {deg + 1}, пропуск")
                    continue
    
                rms = aug['rms']
                if rms <= rms_excellent:
                    q = "excellent"
                elif rms <= rms_good:
                    q = "good"
                elif rms <= rms_warning:
                    q = "warning"
                else:
                    q = "critical"
    
                logger.info(
                    f"  Срез {o}: {aug['n_manual']} ручных + "
                    f"{aug['n_augmented']} атласных = {aug['n_total']} | "
                    f"RMS_all={rms:.4f} Å "
                    f"(manual={aug['rms_manual']:.4f}, "
                    f"init={aug['rms_initial']:.4f}) [{q}]")
    
                slices[str(o)] = {
                    "model": aug['model'].c.tolist(),
                    "model_degree": deg,
                    "rms_angstrom": rms,
                    "rms_manual_angstrom": aug['rms_manual'],
                    "rms_pixels": rms / 0.12,
                    "n_lines": aug['n_total'],
                    "n_manual": aug['n_manual'],
                    "n_augmented": aug['n_augmented'],
                    "quality": q,
                    "is_reference": False,
                    "drift_from_template_pixels": None,
                    "calib_points": aug['calib_points'],
                }
    
            if not slices:
                return None
    
            ref_order = reference_order if reference_order in active_orders else int(min(slices, key=lambda k: slices[k]["rms_angstrom"]))
            slices[str(ref_order)]["is_reference"] = True
            slices[str(ref_order)]["all_peaks"] = [
                float(p) for p in peaks_by_order[ref_order]
            ]
    
            solution = {
                "thar_file": thar_file.name,
                "order_num": ref_order,
                "reference_order": ref_order,
                "model": slices[str(ref_order)]["model"],
                "model_degree": deg,
                "rms": slices[str(ref_order)]["rms_angstrom"],
                "poly_degree": deg,
                "slices": slices,
            }
            solution['calib_points'] = slices[str(ref_order)]['calib_points']
            return solution
    
        def finish(_):
            state["solution"] = build_solution(current_poly_degree)
            plt.close(fig)
    
        tb_lam.on_submit(on_lambda)
        tb_gam.on_submit(on_gamma)
        btn_done.on_clicked(finish)
        fig.canvas.mpl_connect("button_press_event", on_click)
        fig._keep = (tb_lam, tb_gam, btn_done)
    
        # Отрисовать ранее расставленные отметки (если повторный заход)
        draw_marks()
    
        say(f"срезов: {n}; клик по пику → ввод λ → Enter; правый клик — удалить")
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        plt.show(block=True)
    
        # Сохраняем текущие отметки в marks_storage
        for o in active_orders:
            marks_storage[o] = list(state["marks"][o])
    
        if state["solution"] is None:
            state["solution"] = build_solution(current_poly_degree)
    
        sol_candidate = state["solution"]
        if sol_candidate is None:
            logger.warning("Не удалось построить решение (недостаточно точек). Повторите привязку.")
            print("\n! Недостаточно точек для построения решения. Пожалуйста, отметьте линии.")
            continue
    
        # Консольное меню выбора дальнейшего действия
        while True:
            viz_path = visualization_path or (
                thar_file.parent / f"{thar_file.stem}_lambda_delta.png")
            if save_visualization:
                try:
                    visualize_solutions_lambda_delta(sol_candidate, viz_path, block=True)
                except Exception as e:
                    logger.error(f"Ошибка визуализации решений: {e}")
    
            print("\n" + "=" * 60)
            print(f"РЕЗУЛЬТАТ КАЛИБРОВКИ (степень полинома: {current_poly_degree})")
            ref_s = sol_candidate['slices'].get(str(sol_candidate['reference_order']), {})
            print(f"  Опорный срез {sol_candidate['reference_order']}: RMS = {ref_s.get('rms_angstrom', 0.0):.4f} Å")
            print("=" * 60)
            print("Выберите дальнейшее действие:")
            print("  [1] Подтвердить решение (accept)")
            print("  [2] Изменить степень полинома (change polynomial degree)")
            print("  [3] Заново сделать привязку к линиям (retry line identification)")
            print("=" * 60)
    
            user_choice = input("Ваш выбор [1/2/3, Enter=1]: ").strip().lower()
    
            if user_choice in ["", "1", "y", "yes"]:
                logger.info(f"✓ Решение подтверждено пользователем (степень {current_poly_degree})")
                print(f"✓ Решение со степенью {current_poly_degree} принято.\n")
                return sol_candidate
    
            elif user_choice in ["2", "deg", "degree"]:
                while True:
                    deg_input = input(f"Введите новую степень полинома (текущая {current_poly_degree}, рекомендуется 3-5, [Enter=отмена]): ").strip()
                    if not deg_input:
                        break
                    try:
                        new_deg = int(deg_input)
                        if not (1 <= new_deg <= 9):
                            print("! Степень полинома должна быть в диапазоне 1..9")
                            continue
                        print(f"-> Пересчет решения со степенью {new_deg}...")
                        recalculated = build_solution(new_deg)
                        if recalculated is not None:
                            current_poly_degree = new_deg
                            sol_candidate = recalculated
                            state["solution"] = recalculated
                            print(f"✓ Пересчитано со степенью {new_deg}. Открываю обновленный график...")
                            break
                        else:
                            print(f"! Недостаточно точек для степени {new_deg}.")
                    except ValueError:
                        print("! Введите целое число.")
                # Показываем обновленный график и возвращаемся в меню
    
            elif user_choice in ["3", "retry", "r"]:
                print("-> Возврат к интерактивной привязке линий...")
                break  # Выходим из консольного меню и перезапускаем окно разметки 14 субплотов
    
            else:
                print("! Неизвестный вариант. Введите 1, 2 или 3.")
    


def calibrate_first_thar_interactive(
    thar_file: Path,
    trace_file: Path,
    order_num: int = 4,
    atlas_file: Path = Path('thar.dat'),
    gain: float = 2.78,
    ron_e: float = 5.6,
    poly_degree: int = 4,
    peak_params: Optional[dict] = None
) -> Optional[dict]:
    """
    Интерактивная калибровка первого ThAr кадра (reference) для всех 14 срезов.
    """
    return calibrate_all_slices_interactive(
        thar_file=thar_file,
        trace_file=trace_file,
        atlas_file=atlas_file,
        reference_order=order_num,
        poly_degree=poly_degree,
        peak_params=peak_params,
        save_visualization=True,
    )


def calibrate_other_thar_auto(
    thar_file: Path,
    trace_file: Path,
    reference_solution: dict,
    atlas_file: Path = Path('thar.dat'),
    reference_order: int = 4,
    wavelength_tolerance: float = 0.25,
    max_shift_pixels: float = 3.0,
    min_points: int = 5,
    peak_params: dict = None,
    rms_excellent: float = 0.03,
    rms_good: float = 0.09,
    rms_warning: float = 0.25,
) -> Optional[dict]:
    """
    Авто-калибровка последующего ThAr кадра ночи по опорному решению (reference_solution).
    Связывает пики через опорные точки среза с учетом физического дрейфа ночи
    и строит робастный взвешенный полином с sigma-clipping.
    """
    logger.info("=" * 80)
    logger.info(f"АВТО-КАЛИБРОВКА: {thar_file.name} "
                f"(по {reference_solution.get('thar_file', 'reference')})")
    logger.info("=" * 80)

    with fits.open(thar_file) as hdul:
        thar_data = np.maximum(hdul[0].data, 1e-6)
    trace_data = load_trace_data(trace_file)
    if trace_data is None:
        return None
    atlas_lines = load_thar_atlas(atlas_file)
    if len(atlas_lines) == 0:
        return None

    if peak_params is None:
        peak_params = {'prominence_sigma': 5.0,
                       'width_range': (1.0, 7.5),
                       'distance_pixels': 10}

    ref_slices = reference_solution.get("slices", {})
    poly_degree = reference_solution.get("poly_degree", 4)
    slices_out = {}

    for order in range(1, 15):
        ref = ref_slices.get(str(order))
        if ref is None:
            continue

        x, flux = extract_order_summed(thar_data, trace_data, order)
        if x is None:
            logger.warning(f"  Срез {order}: извлечь не удалось")
            continue
        peaks = np.asarray(find_peaks_for_order(x, flux, peak_params), dtype=float)

        ref_pts = ref.get("calib_points", {})
        matched_pairs = []
        unmatched_peaks = list(peaks)
        slice_drift_px = 0.0

        if ref_pts and len(peaks) >= min_points:
            matched_pairs, unmatched_peaks = match_peaks(
                peaks.tolist(), ref_pts, search_radius_pixels=max_shift_pixels
            )
            if matched_pairs:
                offsets = [m['pixel_offset'] for m in matched_pairs]
                slice_drift_px = float(np.median(offsets))

        all_matched_px = [m['found_pixel'] for m in matched_pairs]
        all_matched_wl = [m['wavelength'] for m in matched_pairs]
        weights = [5.0] * len(all_matched_px)

        if len(all_matched_px) >= poly_degree + 1:
            temp_model = fit_dispersion_poly(all_matched_px, all_matched_wl, poly_degree)
        elif 'model' in ref:
            temp_model = np.poly1d(ref['model'])
        else:
            temp_model = None

        if temp_model is not None and len(unmatched_peaks) > 0:
            pred_wls = temp_model(np.array(unmatched_peaks) - slice_drift_px)
            for p_unm, w_pred in zip(unmatched_peaks, pred_wls):
                la = find_unambiguous_atlas_line(
                    float(w_pred), atlas_lines, max_dist=wavelength_tolerance, min_separation=0.10
                )
                if la is not None:
                    all_matched_px.append(float(p_unm))
                    all_matched_wl.append(float(la))
                    weights.append(1.0)

        if len(all_matched_px) < min_points:
            logger.info(f"  Срез {order}: {len(all_matched_px)} совпадений < {min_points} "
                        f"→ reference-модель")
            slices_out[str(order)] = {
                "model": ref["model"],
                "model_degree": ref["model_degree"],
                "rms_angstrom": ref["rms_angstrom"],
                "rms_pixels": ref.get("rms_pixels", 0.0),
                "n_lines": len(all_matched_px),
                "quality": ref.get("quality", "unknown"),
                "is_reference": False,
                "drift_from_template_pixels": slice_drift_px,
                "calib_points": {},
            }
            continue

        all_matched_px = np.array(all_matched_px, dtype=float)
        all_matched_wl = np.array(all_matched_wl, dtype=float)
        weights = np.array(weights, dtype=float)
        srt = np.argsort(all_matched_px)
        all_matched_px = all_matched_px[srt]
        all_matched_wl = all_matched_wl[srt]
        weights = weights[srt]

        model, kept_mask = fit_dispersion_poly(
            all_matched_px.tolist(),
            all_matched_wl.tolist(),
            poly_degree,
            weights=weights,
            niter=5,
            sigclip=2.5,
            max_residual=max(wavelength_tolerance, 0.20),
            return_mask=True,
        )

        clean_px = all_matched_px[kept_mask]
        clean_wl = all_matched_wl[kept_mask]
        rms = float(np.sqrt(np.mean((clean_wl - model(clean_px)) ** 2)))

        if rms <= rms_excellent:
            q = "excellent"
        elif rms <= rms_good:
            q = "good"
        elif rms <= rms_warning:
            q = "warning"
        else:
            q = "critical"

        logger.info(f"  Срез {order:2d}: {len(clean_px)} линий (дрейф {slice_drift_px:+.2f} px), "
                    f"RMS={rms:.4f} Å [{q}]")
        slices_out[str(order)] = {
            "model": model.c.tolist(),
            "model_degree": poly_degree,
            "rms_angstrom": rms,
            "rms_pixels": rms / 0.12,
            "n_lines": len(clean_px),
            "quality": q,
            "is_reference": False,
            "drift_from_template_pixels": slice_drift_px,
            "calib_points": {str(float(p)): float(w) for p, w in zip(clean_px, clean_wl)},
        }

    if not slices_out:
        return None

    ref_order = reference_order if str(reference_order) in slices_out else int(min(slices_out, key=lambda k: slices_out[k]["rms_angstrom"]))
    slices_out[str(ref_order)]["is_reference"] = True

    return {
        "thar_file": thar_file.name,
        "order_num": ref_order,
        "reference_order": ref_order,
        "model": slices_out[str(ref_order)]["model"],
        "model_degree": poly_degree,
        "rms": slices_out[str(ref_order)]["rms_angstrom"],
        "calib_points": slices_out[str(ref_order)]["calib_points"],
        "poly_degree": poly_degree,
        "slices": slices_out,
    }


def calibrate_all_slices_auto(
    thar_file: Path,
    trace_file: Path,
    reference_order: int,
    reference_solution: dict,
    atlas_file: Path,
    poly_degree: int = 4,
    rms_excellent: float = 0.03,
    rms_good: float = 0.09,
    rms_warning: float = 0.25,
    pixel_tolerance: float = 0.5,
    wavelength_tolerance: float = 0.5,
    peak_params: dict = None,
    compare_template: bool = False
) -> Optional[dict]:
    """
    Автоматическая калибровка всех срезов последующих ThAr спектров ночи.
    """
    return calibrate_other_thar_auto(
        thar_file=thar_file,
        trace_file=trace_file,
        reference_solution=reference_solution,
        atlas_file=atlas_file,
        reference_order=reference_order,
        wavelength_tolerance=wavelength_tolerance,
        peak_params=peak_params,
        rms_excellent=rms_excellent,
        rms_good=rms_good,
        rms_warning=rms_warning,
    )







# =============================================================================
# ВИЗУАЛИЗАЦИЯ
# =============================================================================
def visualize_all_slices_calibration(calibration_data: dict, output_file: Path) -> bool:
    """
    Создаёт сводную визуализацию калибровки для всех 14 срезов (сетка 2 столбца по 7 строк):
    - Для каждого среза отображаются невязки фита к линиям атласа: Δλ = λ_atlas - λ_model(px).
    - В углу субплота выводится информация о качестве (RMS, число линий) и среднем дрейфе
      относительно первого опорного кадра ночи (reference_solution.json).
    """
    try:
        import matplotlib.pyplot as plt

        slices = calibration_data.get('slices', {})
        if not slices:
            logger.error("visualize_all_slices_calibration: нет данных срезов в calibration_data")
            return False

        reference_order = calibration_data.get('reference_order', 4)
        reference_solution = load_calibration_solution(output_file.parent / "reference_solution.json")

        orders = sorted(int(k) for k in slices.keys())
        n = len(orders)
        ncols = 2 if n > 7 else 1
        nrows = (n + ncols - 1) // ncols

        fig, grid = plt.subplots(
            nrows, ncols,
            figsize=(16, 2.0 * nrows),
            sharex='col', squeeze=False
        )

        quality_colors = {
            'excellent': 'green',
            'good': 'blue',
            'warning': 'orange',
            'critical': 'red'
        }

        all_drifts = []

        for i, order in enumerate(orders):
            r, c = i % nrows, i // nrows
            ax = grid[r, c]
            slice_data = slices[str(order)]
            model = np.poly1d(slice_data['model'])
            color = quality_colors.get(slice_data.get('quality', 'good'), 'gray')

            pts = slice_data.get('calib_points', {})
            px_arr = np.array([float(k) for k in pts.keys()]) if pts else np.array([])
            wl_arr = np.array([float(v) for v in pts.values()]) if pts else np.array([])

            if len(px_arr) > 0:
                residuals = wl_arr - model(px_arr)
                ax.scatter(wl_arr, residuals, s=18, color=color, alpha=0.8,
                           edgecolor='black', linewidth=0.3, zorder=5)

            drift_str = "дрейф: 0.00 px (REF)"
            if reference_solution:
                ref_slices = reference_solution.get('slices', {})
                ref_sdata = ref_slices.get(str(order))
                if ref_sdata and 'calib_points' in ref_sdata and pts:
                    ref_pts = ref_sdata['calib_points']
                    d_pixels = []
                    for p_cur, w_cur in zip(px_arr, wl_arr):
                        for p_ref_str, w_ref in ref_pts.items():
                            if abs(float(w_ref) - w_cur) < 0.02:
                                d_pixels.append(p_cur - float(p_ref_str))
                                break
                    if d_pixels:
                        med_drift = float(np.median(d_pixels))
                        all_drifts.append(med_drift)
                        drift_str = f"дрейф: {med_drift:+.2f} px"
                    else:
                        drift_str = "дрейф: н/д"
                elif calibration_data.get('thar_file') == reference_solution.get('thar_file'):
                    drift_str = "опорный кадр"

            ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.6)
            ax.axhspan(-0.05, 0.05, color='gray', alpha=0.10)

            beam = "U" if order <= 7 else "L"
            title = f"Срез {order:02d} ({beam})" + (" [REF]" if order == reference_order else "")
            title += f" | RMS={slice_data['rms_angstrom']:.4f} Å | {slice_data.get('n_lines', len(px_arr))} лин. | {drift_str}"
            ax.text(0.02, 0.90, title, transform=ax.transAxes, fontsize=8, va='top',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.25))

            ax.set_ylabel("Δλ (невязка), Å", fontsize=8)
            ax.set_ylim(-0.25, 0.25)
            ax.grid(True, alpha=0.25, linestyle=':')
            ax.tick_params(labelsize=7)

        for i in range(n, nrows * ncols):
            r, c = i % nrows, i // nrows
            grid[r, c].set_visible(False)

        for c in range(ncols):
            grid[nrows - 1, c].set_xlabel("Длина волны λ, Å", fontsize=10, fontweight='bold')

        mean_drift_info = f" | Средний дрейф ночи: {np.mean(all_drifts):+.2f} px" if all_drifts else ""
        fig.suptitle(
            f"Калибровка ThAr (невязки к линиям атласа): {calibration_data.get('thar_file', '')}\n"
            f"Опорный срез: №{reference_order}{mean_drift_info}",
            fontsize=12, fontweight='bold'
        )

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        output_file.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        logger.info(f"✓ Диагностический график калибровки сохранён: {output_file}")
        plt.close(fig)
        return True
    except Exception as e:
        logger.error(f"Ошибка создания визуализации: {e}")
        import traceback
        traceback.print_exc()
        return False



def visualize_reference_order_all_thars(
    calib_dir: Path,
    reference_file: Path,
    output_file: Path,
    data_dir: Path
) -> bool:
    """
    Создаёт визуализацию РЕАЛЬНЫХ экстрагированных профилей опорных срезов всех ThAr
    
    Показывает:
    - Реальный профиль опорного среза каждого ThAr в шкале длин волн
    - Вертикальные линии на длинах волн из интерактивной калибровки
    - Проверка компенсации сдвигов пиков автоматической калибровкой
    
    Parameters:
    -----------
    calib_dir : Path
        Директория с *_FULL.json файлами
    reference_file : Path
        Файл reference_solution.json
    output_file : Path
        Путь для сохранения PNG
    data_dir : Path
        Корневая директория с данными (для поиска ThAr и trace файлов)
    
    Returns:
    --------
    bool : True если успешно
    """
    try:
        import matplotlib.pyplot as plt
        from scipy.interpolate import interp1d
        
        # Загрузить reference решение
        ref_solution = load_calibration_solution(reference_file)
        if not ref_solution:
            logger.error("Не удалось загрузить reference решение")
            return False
        
        # Получить длины волн из интерактивной калибровки
        ref_calib_points = ref_solution.get('calib_points', {})
        manual_wavelengths = sorted([float(w) for w in ref_calib_points.values()])
        
        logger.info(f"Интерактивно отождествлено {len(manual_wavelengths)} линий")
        
        # Найти все *_FULL.json файлы
        full_files = sorted(calib_dir.glob('*_FULL.json'))
        if not full_files:
            logger.warning("Нет *_FULL.json файлов для визуализации")
            return False
        
        logger.info(f"Найдено {len(full_files)} откалиброванных ThAr")
        
        # Для каждого ThAr извлечь реальный профиль
        thar_profiles = []
        
        for full_file in full_files:
            solution = load_calibration_solution(full_file)
            if not solution or 'slices' not in solution:
                continue
            
            thar_filename = solution['thar_file']
            ref_order = solution['reference_order']
            ref_slice = solution['slices'].get(str(ref_order))
            
            if not ref_slice:
                continue
            
            # Найти ThAr FITS файл и trace файл
            thar_file = data_dir / thar_filename
            
            # Найти соответствующий trace файл (базируясь на имени ThAr)
            trace_dir = data_dir / 'TRACED_ORDERS'
            # Ищем trace файл который соответствует этому ThAr
            # Обычно это *_traced.json для того же кадра
            trace_file = None
            for trace_candidate in trace_dir.glob('*_traced.json'):
                # Попробуем найти по совпадению базового имени
                if thar_filename.replace('.fits', '') in trace_candidate.stem:
                    trace_file = trace_candidate
                    break
            
            if not trace_file or not trace_file.exists():
                # Попробуем альтернативный способ - ищем первый попавшийся trace
                traces = list(trace_dir.glob('*_traced.json'))
                if traces:
                    trace_file = traces[0]  # Используем первый (они все одинаковые для flat)
            
            if not thar_file.exists() or not trace_file:
                logger.warning(f"Пропуск {thar_filename}: файлы не найдены")
                continue
            
            # Загрузить ThAr изображение
            with fits.open(thar_file) as hdul:
                thar_data = hdul[0].data
            
            # Загрузить трассировку
            trace_data = load_trace_data(trace_file)
            if not trace_data:
                logger.warning(f"Пропуск {thar_filename}: нет трассировки")
                continue
            
            # Извлечь спектр опорного среза
            x_coords, flux = extract_order_summed(thar_data, trace_data, ref_order)
            if x_coords is None or flux is None:
                logger.warning(f"Пропуск {thar_filename}: не удалось извлечь срез {ref_order}")
                continue
            
            # Получить модель λ(pixel)
            model = np.poly1d(ref_slice['model'])
            
            # Преобразовать в шкалу длин волн
            wavelengths = model(x_coords)
            
            thar_profiles.append({
                'filename': thar_filename,
                'wavelengths': wavelengths,
                'flux': flux,
                'quality': ref_slice.get('quality', 'unknown'),
                'order': ref_order
            })
            
            logger.info(f"  Загружен {thar_filename}: {len(flux)} точек")
        
        if not thar_profiles:
            logger.warning("Не удалось загрузить ни одного профиля")
            return False
        
        # Создать субплоты (индивидуальные + 1 сводный)
        n_thars = len(thar_profiles)
        fig, axes = plt.subplots(n_thars + 1, 1, figsize=(16, 4*n_thars + 4), sharex=True)
        
        # axes всегда будет списком (даже если 1 ThAr)
        if not isinstance(axes, np.ndarray):
            axes = [axes]
        
        # Диапазон длин волн
        if manual_wavelengths:
            lambda_min = min(manual_wavelengths) - 10
            lambda_max = max(manual_wavelengths) + 10
        else:
            # Если нет ручных длин волн, используем диапазон первого профиля
            lambda_min = min(thar_profiles[0]['wavelengths'])
            lambda_max = max(thar_profiles[0]['wavelengths'])
        
        # Цвета качества
        quality_colors = {
            'excellent': 'green',
            'good': 'blue',
            'warning': 'orange',
            'critical': 'red',
            'unknown': 'gray'
        }
        
        # Построить каждый профиль
        for idx, profile in enumerate(thar_profiles):
            ax = axes[idx]
            
            # Нарисовать реальный профиль
            ax.plot(profile['wavelengths'], profile['flux'], 'b-', 
                   linewidth=0.5, alpha=0.8)
            
            # Вертикальные линии на интерактивных длинах волн
            for wl in manual_wavelengths:
                if lambda_min <= wl <= lambda_max:
                    ax.axvline(wl, color='red', linestyle=':', 
                              alpha=0.7, linewidth=0.4)
            
            # Метка
            color = quality_colors.get(profile['quality'], 'gray')
            label = f"{profile['filename']} (срез {profile['order']})"
            if idx == 0:
                label += " [ИНТЕРАКТИВНАЯ]"
            
            ax.text(0.01, 0.95, label, transform=ax.transAxes,
                   fontsize=10, verticalalignment='top', fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))
            
            ax.set_ylabel('Поток (ADU)', fontsize=9)
            ax.grid(True, alpha=0.3, linestyle=':')
            ax.set_xlim(lambda_min, lambda_max)
            
            if idx < n_thars:
                ax.set_xticklabels([])
        
        # СВОДНЫЙ ГРАФИК ВНИЗУ - все ThAr наложенные
        ax_combined = axes[-1]
        
        # Цвета для разных ThAr
        colors = plt.cm.tab10(np.linspace(0, 1, n_thars))
        
        for idx, profile in enumerate(thar_profiles):
            # Рисуем каждый спектр со своей шкалой λ (БЕЗ интерполяции)
            ax_combined.plot(profile['wavelengths'], profile['flux'], 
                           color=colors[idx], linewidth=0.7, alpha=0.6,
                           label=profile['filename'])
        
        # Вертикальные линии на интерактивных λ
        for wl in manual_wavelengths:
            if lambda_min <= wl <= lambda_max:
                ax_combined.axvline(wl, color='red', linestyle=':', 
                                  alpha=0.8, linewidth=0.7)
        
        # Настройки сводного графика
        ax_combined.set_ylabel('Поток (ADU)', fontsize=9)
        ax_combined.set_xlabel('Длина волны (Å)', fontsize=12, fontweight='bold')
        ax_combined.grid(True, alpha=0.3, linestyle=':')
        ax_combined.set_xlim(lambda_min, lambda_max)
       # ax_combined.legend(fontsize=8, loc='upper right', ncol=2)
        
        # Метка
        ax_combined.text(0.01, 0.95, 'ВСЕ ThAr НАЛОЖЕННЫЕ', 
                       transform=ax_combined.transAxes,
                       fontsize=11, verticalalignment='top', fontweight='bold',
                       bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
        
        # Заголовок
        title = f'Опорные срезы всех ThAr в шкале длин волн\n'
        title += f'Красные пунктиры = интерактивно отождествлённые длины волн ({len(manual_wavelengths)} линий)'
        fig.suptitle(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Визуализация реальных профилей сохранена: {output_file}")
        plt.close()
        
        return True
        
    except Exception as e:
        logger.error(f"Ошибка создания визуализации ThAr: {e}")
        import traceback
        traceback.print_exc()
        return False


# =============================================================================
# СОХРАНЕНИЕ/ЗАГРУЗКА
# =============================================================================

def save_calibration_solution(solution: dict, output_file: Path) -> bool:
    """Сохраняет калибровочное решение в JSON"""
    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(solution, f, indent=2)
        logger.info(f"✓ Решение сохранено: {output_file}")
        return True
    except Exception as e:
        logger.error(f"Ошибка сохранения {output_file}: {e}")
        return False


def load_calibration_solution(input_file: Path) -> Optional[dict]:
    """Загружает калибровочное решение из JSON"""
    try:
        with open(input_file, 'r') as f:
            solution = json.load(f)
        logger.info(f"✓ Решение загружено: {input_file}")
        return solution
    except Exception as e:
        logger.error(f"Ошибка загрузки {input_file}: {e}")
        return None


# =============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# =============================================================================

def main():
    """Главная функция с поддержкой различных режимов калибровки"""
    import argparse
    
    # parser = argparse.ArgumentParser(description='Автоматическая калибровка ThAr')
    # subparsers = parser.add_subparsers(dest='mode', help='Режим работы')
    
    # # Режим 1: Интерактивная калибровка одного среза
    # interactive = subparsers.add_parser('interactive',
    #     help='Интерактивная калибровка одного среза')
    # interactive.add_argument('thar_file', help='ThAr FITS файл')
    # interactive.add_argument('trace_file', help='JSON трассировка')
    # interactive.add_argument('--order', type=int, default=11, help='Номер среза')
    # interactive.add_argument('--atlas', default='thar.dat', help='Файл атласа ThAr')
    # interactive.add_argument('--output', required=True, help='Выходной JSON файл')
    # interactive.add_argument('--gain', type=float, default=2.0)
    # interactive.add_argument('--ron', type=float, default=5.6)
    
    # # Режим 2: Распространение калибровки на все срезы
    # expand = subparsers.add_parser('expand-calibration',
    #     help='Распространить калибровку одного среза на все 14 срезов')
    # expand.add_argument('thar_file', help='ThAr FITS файл')
    # expand.add_argument('trace_file', help='JSON трассировка')
    # expand.add_argument('--reference', required=True,
    #     help='JSON с калибровкой одного среза (например, test.json)')
    # expand.add_argument('--reference-order', type=int, default=11,
    #     help='Номер опорного среза (по умолчанию 11)')
    # expand.add_argument('--poly-degree', type=int, default=4,
    #     help='Степень полинома (по умолчанию 4)')
    # expand.add_argument('--atlas', default='thar.dat', help='Файл атласа ThAr')
    # expand.add_argument('--output', required=True,
    #     help='Выходной JSON файл с калибровкой всех срезов')
    # expand.add_argument('--visualize', 
    #     help='Создать визуализацию дисперсионных кривых (PNG файл)')
    
    # # Режим 3: Автоматическая калибровка одного среза (старый режим)
    # auto = subparsers.add_parser('auto',
    #     help='Автоматическая калибровка одного среза на основе reference')
    # auto.add_argument('thar_file', help='ThAr FITS файл')
    # auto.add_argument('trace_file', help='JSON трассировка')
    # auto.add_argument('--order', type=int, default=11, help='Номер среза')
    # auto.add_argument('--reference', required=True, help='Reference калибровка')
    # auto.add_argument('--atlas', default='thar.dat', help='Файл атласа ThAr')
    # auto.add_argument('--output', help='Выходной JSON файл')
    # auto.add_argument('--gain', type=float, default=2.0)
    # auto.add_argument('--ron', type=float, default=5.6)
    
    # args = parser.parse_args()
    
    # if not args.mode:
    #     parser.print_help()
    #     return
    
    # # === РЕЖИМ: ИНТЕРАКТИВНАЯ КАЛИБРОВКА ===
    # if args.mode == 'interactive':
    #     solution = calibrate_first_thar_interactive(
    #         thar_file=Path(args.thar_file),
    #         trace_file=Path(args.trace_file),
    #         order_num=args.order,
    #         atlas_file=Path(args.atlas),
    #         gain=args.gain,
    #         ron_e=args.ron
    #     )
        
    #     if solution:
    #         save_calibration_solution(solution, Path(args.output))
    #     else:
    #         logger.error("Интерактивная калибровка не завершена")
    
    # # === РЕЖИМ: РАСПРОСТРАНЕНИЕ КАЛИБРОВКИ ===
    # elif args.mode == 'expand-calibration':
    #     logger.info("="*80)
    #     logger.info("РАСПРОСТРАНЕНИЕ КАЛИБРОВКИ НА ВСЕ СРЕЗЫ")
    #     logger.info("="*80)
        
    #     # Загрузить reference решение
    #     ref_solution = load_calibration_solution(Path(args.reference))
    #     if ref_solution is None:
    #         logger.error(f"Не удалось загрузить reference: {args.reference}")
    #         return
        
    #     logger.info(f"✓ Загружено решение для среза №{args.reference_order}")
    #     logger.info(f"  RMS: {ref_solution.get('rms', 0):.4f} Å")
    #     logger.info(f"  Точек: {ref_solution.get('n_points', 0)}")
    #     logger.info(f"  Степень полинома: {ref_solution.get('model_degree', 0)}")
        
    #     # Откалибровать все 14 срезов
    #     full_solution = calibrate_all_slices_auto(
    #         thar_file=Path(args.thar_file),
    #         trace_file=Path(args.trace_file),
    #         reference_order=args.reference_order,
    #         reference_solution=ref_solution,
    #         atlas_file=Path(args.atlas),
    #         poly_degree=args.poly_degree
    #     )
        
    #     if full_solution:
    #         save_calibration_solution(full_solution, Path(args.output))
    #         logger.info(f"\n✅ ГОТОВО! Откалибровано {len(full_solution['slices'])}/14 срезов")
    #         logger.info(f"   Результат сохранен: {args.output}")
            
    #         # Создать визуализацию, если указано
    #         if args.visualize:
    #             logger.info("\nСоздание визуализации...")
    #             visualize_all_slices_calibration(full_solution, Path(args.visualize))
    #     else:
    #         logger.error("Калибровка не удалась")
    
    # # === РЕЖИМ: АВТОМАТИЧЕСКАЯ КАЛИБРОВКА ===
    # elif args.mode == 'auto':
        # ref_solution = load_calibration_solution(Path(args.reference))
        # if ref_solution is None:
        #     return
        
        # solution = calibrate_thar_auto(
        #     thar_file=Path(args.thar_file),
        #     trace_file=Path(args.trace_file),
        #     order_num=args.order,
        #     reference_solution=ref_solution,
        #     atlas_file=Path(args.atlas),
        #     gain=args.gain,
        #     ron_e=args.ron
        # )
        
        # if solution and args.output:
        #     save_calibration_solution(solution, Path(args.output))
        # elif solution:
        #     print("\n" + "="*80)
        #     print("РЕШЕНИЕ:")
        #     print("="*80)
        #     print(json.dumps(solution, indent=2))

    full_solution = load_calibration_solution(Path('/data/Observations/test_pyzeeman_final/CALIBRATIONS/o031_CRR_bt_FULL.json'))
    visualize_all_slices_calibration(full_solution, Path('/data/Observations/test_pyzeeman_final/CALIBRATIONS/test_plot.pdf'))


if __name__ == '__main__':
    main()
