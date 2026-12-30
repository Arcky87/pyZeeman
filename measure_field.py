#!/usr/bin/env python3
"""
measure_field.py - Измерение продольного магнитного поля звезд <Bz> по спектрополяриметрии.

Реализация метода Баньюло (Bagnulo et al. 2012, arXiv:1112.3969, Section 3)
для двух экспозиций с поворотом фазовой пластинки на 90 градусов.
"""

import json
import logging
import argparse
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.signal import savgol_filter
from scipy.stats import norm
from scipy.interpolate import make_smoothing_spline
from scipy import interpolate

import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Физические и методические константы
CONST_ZEEMAN = -4.6686e-13  # e / (4 * pi * m_e * c^2) в Ангстремах^-1 * Гаусс^-1


def load_barycorr_vector(filepath):
    """
    Загружает 1D спектр из файла FITS (_barycorr_1.fits или _barycorr_2.fits).
    Возвращает (wl, flux, error, header).
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Файл не найден: {filepath}")

    with fits.open(filepath) as hdul:
        primary = hdul[0]
        header = primary.header.copy()
        flux = np.ascontiguousarray(primary.data, dtype=np.float64)

        if len(hdul) > 1 and hdul[1].data is not None:
            tb = hdul[1].data
            wl_col = 'wavelength' if 'wavelength' in tb.names else 'WAVELENGTH'
            err_col = 'error' if 'error' in tb.names else 'ERROR'
            fl_col = 'flux' if 'flux' in tb.names else 'FLUX'
            wl = np.ascontiguousarray(tb[wl_col], dtype=np.float64)
            if err_col in tb.names:
                err = np.ascontiguousarray(tb[err_col], dtype=np.float64)
            else:
                err = np.sqrt(np.maximum(flux, 1.0))
            if fl_col in tb.names and flux is None:
                flux = np.ascontiguousarray(tb[fl_col], dtype=np.float64)
        else:
            npix = len(flux)
            crval1 = header.get('CRVAL1', 0.0)
            cdelt1 = header.get('CDELT1', 1.0)
            crpix1 = header.get('CRPIX1', 1.0)
            wl = crval1 + (np.arange(npix) - (crpix1 - 1.0)) * cdelt1
            err = np.sqrt(np.maximum(flux, 1.0))

    # Санитизация: заменяем любые невалидные значения (NaN, Inf) на краях интерполяцией
    if flux is not None:
        nan_m = ~np.isfinite(flux)
        if np.any(nan_m):
            valid_idx = np.flatnonzero(~nan_m)
            if len(valid_idx) > 0:
                flux[nan_m] = np.interp(np.flatnonzero(nan_m), valid_idx, flux[valid_idx])
    if err is not None:
        nan_e = ~np.isfinite(err)
        if np.any(nan_e):
            valid_idx = np.flatnonzero(~nan_e)
            if len(valid_idx) > 0:
                err[nan_e] = np.interp(np.flatnonzero(nan_e), valid_idx, err[valid_idx])

    return wl, flux, err, header



def put_on_common_grid(wl_list, flux_list, err_list=None):
    """
    Приводит несколько одномерных спектров к строго общей равномерной сетке.
    """
    lo = max(float(w[0]) for w in wl_list)
    hi = min(float(w[-1]) for w in wl_list)
    if lo >= hi:
        raise ValueError(f"Нет перекрытия длин волн: lo={lo:.2f}, hi={hi:.2f}")

    step = min(float(np.median(np.diff(w))) for w in wl_list)
    npts = int(np.floor((hi - lo) / step)) + 1
    common_wl = lo + np.arange(npts, dtype=np.float64) * step

    res_fluxes = []
    for w, f in zip(wl_list, flux_list):
        rf = np.interp(common_wl, w, f)
        res_fluxes.append(rf)

    res_errs = []
    if err_list is not None:
        for w, e in zip(wl_list, err_list):
            re = np.interp(common_wl, w, e)
            res_errs.append(re)
        return common_wl, res_fluxes, res_errs

    return common_wl, res_fluxes


def adjust_intensity(i1, i2, poly_order=2):
    """
    Подстройка относительного уровня двух каналов полиномом низкой степени.
    Устраняет макроскопический дисбаланс освещенности щели/каналов.
    """
    npix = len(i1)
    x = np.linspace(-1.0, 1.0, npix)

    ratio = i1 / np.maximum(i2, 1e-6)
    valid = np.isfinite(ratio) & (ratio > 0.01) & (ratio < 100.0)
    if np.sum(valid) > poly_order + 1:
        coef = np.polyfit(x[valid], ratio[valid], poly_order)
        corr = np.polyval(coef, x)
        corr = np.clip(corr, 0.1, 10.0)
        i2_adj = i2 * corr
    else:
        i2_adj = i2.copy()

    return i1, i2_adj


def normalize_iraf(w, r, order=5, niter=5, low_rej=2.0, high_rej=3.0, mask=None):
    """
    Итеративная подгонка континуума с sigma-clipping (асимметричная отбраковка).
    """
    x = 2.0 * (w - w[0]) / (w[-1] - w[0]) - 1.0
    if mask is None:
        mask = np.ones_like(w, dtype=bool)

    xm, rm = x[mask], r[mask]
    coef = np.polyfit(xm, rm, order)

    for _ in range(niter):
        contm = np.polyval(coef, xm)
        resid = rm - contm
        std = np.std(resid)
        if std <= 0:
            break
        idx = (resid > -low_rej * std) & (resid < high_rej * std)
        if np.sum(idx) <= order + 1:
            break
        coef = np.polyfit(xm[idx], rm[idx], order)

    cont = np.polyval(coef, x)
    cont = np.maximum(cont, 1e-6)
    return r / cont, cont, coef


def interactive_normalize(w, r, order=5, niter=5, low_rej=2.0, high_rej=3.0,
                          title="Нормировка", excluded_regions=None):
    """
    Интерактивная подгонка континуума для пользователя.
    Показывает исходный спектр и континуум, дает возможность изменить параметры или подтвердить.
    Управление:
      - Выделение мышью на верхнем графике — добавить диапазон в исключения
      - Enter — принять результат
      - 'c'   — очистить все исключения
      - 'o'   — изменить порядок полинома
      - 'l'   — изменить low_rej
      - 'h'   — изменить high_rej
    Возвращает: (norm_r, cont, coef, excluded_regions)
    """
    cur_order = order
    cur_low = low_rej
    cur_high = high_rej
    excluded_regions = list(excluded_regions) if excluded_regions else []
    state = {'done': False, 'dirty': True, 'pending': []}

    def on_select(xmin, xmax):
        if abs(xmax - xmin) < 1.0:      # игнорируем случайные клики
            return
        state['pending'].append((min(xmin, xmax), max(xmin, xmax)))

    def on_key(event):
        k = event.key
        if k == 'enter':
            state['done'] = True
        elif k == 'c':
            excluded_regions.clear()
            state['dirty'] = True
        elif k in ('o', 'l', 'h'):
            prompts = {'o': "Порядок полинома: ",
                       'l': "low_rej: ", 'h': "high_rej: "}
            try:
                val = input(prompts[k]).strip()
                if val:
                    if k == 'o':   cur_order = int(val)
                    elif k == 'l': cur_low  = float(val)
                    else:          cur_high = float(val)
                    state['dirty'] = True
            except ValueError:
                print("Некорректное значение, игнорирую.")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.canvas.mpl_connect('key_press_event', on_key)

    span = None
    norm_r = cont = coef = None

    while not state['done']:
        if not plt.fignum_exists(fig.number):
            break

        if state['pending']:
            excluded_regions.extend(state['pending'])
            state['pending'].clear()
            state['dirty'] = True

        if state['dirty']:
            mask = np.isfinite(w) & np.isfinite(r)
            for xmin, xmax in excluded_regions:
                mask &= ~((w >= xmin) & (w <= xmax))

            if np.sum(mask) < cur_order + 2:
                print(f"Слишком мало точек ({np.sum(mask)}) для порядка {cur_order}.")
                state['dirty'] = False
            else:
                norm_r, cont, coef = normalize_iraf(
                    w, r, order=cur_order, niter=niter,
                    low_rej=cur_low, high_rej=cur_high, mask=mask
                )

                ax1.clear(); ax2.clear()
                ax1.set_title(
                    f"{title} (order={cur_order}, low={cur_low}, high={cur_high}, "
                    f"искл.: {len(excluded_regions)}) | "
                    "Enter-принять, c-очистить, o/l/h-параметры",
                    fontsize=10
                )
                ax1.plot(w, r, 'k-', lw=0.8, label='Спектр')
                ax1.plot(w, cont, 'r-', lw=1.5, label='Континуум')
                for xmin, xmax in excluded_regions:
                    ax1.axvspan(xmin, xmax, color='gray', alpha=0.4, zorder=0)

                ax1.legend(loc='best'); ax1.set_ylabel('Поток'); ax1.grid(True, alpha=0.3)
                ax2.plot(w, norm_r, 'b-', lw=0.8)
                ax2.axhline(1.0, color='r', linestyle='--', lw=1.0)
                for xmin, xmax in excluded_regions:
                    ax2.axvspan(xmin, xmax, color='gray', alpha=0.4, zorder=0)

                ax2.set_xlabel('Длина волны (Å)')
                ax2.set_ylabel('Нормированный поток')
                ax2.grid(True, alpha=0.3)

                fig.tight_layout()
                fig.canvas.draw()

                if span is not None:
                    span.disconnect_events()
                span = SpanSelector(ax1, on_select, "horizontal", useblit=False,
                                    props=dict(alpha=0.3, facecolor="red"))

                state['dirty'] = False
        plt.pause(0.05)
    plt.close(fig) 

    if norm_r is None:
        norm_r, cont, coef = normalize_iraf(
            w, r, order=order, niter=niter, low_rej=low_rej, high_rej=high_rej
        )
    return norm_r, cont, coef, excluded_regions


        # norm_r, cont, coef = normalize_iraf(
        #     w, r, order=cur_order, niter=niter,
        #     low_rej=cur_low, high_rej=cur_high
        # )

        # fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        # ax1.set_title(f"{title} (order={cur_order}, low_rej={cur_low}, high_rej={cur_high})")
        # ax1.plot(w, r, 'k-', lw=0.8, label='Спектр')
        # ax1.plot(w, cont, 'r-', lw=1.5, label='Континуум')
        # ax1.legend(loc='best')
        # ax1.set_ylabel('Поток')
        # ax1.grid(True, alpha=0.3)

        # ax2.plot(w, norm_r, 'b-', lw=0.8)
        # ax2.axhline(1.0, color='r', linestyle='--', lw=1.0)
        # ax2.set_xlabel('Длина волны (Å)')
        # ax2.set_ylabel('Нормированный поток')
        # ax2.grid(True, alpha=0.3)

        # print("\n" + "=" * 60)
        # print(f"Интерактивная проверка континуума: {title}")
        # print(f"Текущие параметры: order={cur_order}, low_rej={cur_low}, high_rej={cur_high}")
        # print("Команды:")
        # print("  Enter / 'ok' - принять результат")
        # print("  'o <int>'    - изменить степень полинома (например: o 6)")
        # print("  'l <float>'  - изменить порог отсечки снизу (например: l 1.5)")
        # print("  'h <float>'  - изменить порог отсечки сверху (например: h 2.5)")
        # print("=" * 60)

        # plt.tight_layout()
        # plt.show(block=False)
        # plt.pause(0.1)

        # user_input = input("Ваш выбор [Enter для продолжения]: ").strip()
        # plt.close(fig)

        # if user_input == "" or user_input.lower() == "ok":
        #     return norm_r, cont, coef

        # parts = user_input.split()
        # cmd = parts[0].lower()
        # if cmd == 'o' and len(parts) > 1:
        #     try:
        #         cur_order = int(parts[1])
        #     except ValueError:
        #         print("Некорректное значение степени")
        # elif cmd == 'l' and len(parts) > 1:
        #     try:
        #         cur_low = float(parts[1])
        #     except ValueError:
        #         print("Некорректное значение low_rej")
        # elif cmd == 'h' and len(parts) > 1:
        #     try:
        #         cur_high = float(parts[1])
        #     except ValueError:
        #         print("Некорректное значение high_rej")
        # else:
        #     print("Неизвестная команда, повторите ввод")
def regress_origin(x, y, w):
    """
    Взвешенная линейная регрессия через начало координат: y = b * x.
    Возвращает b, sigma_b (формальная), chi2, chi2_red.
    """
    denom = np.sum(w * x**2)
    if denom <= 0:
        return 0.0, 0.0, 0.0, 0.0

    b = np.sum(w * x * y) / denom
    resid = y - b * x
    chi2 = np.sum(w * resid**2)
    dof = max(len(x) - 1, 1)
    chi2_red = chi2 / dof
    sigma_b = np.sqrt(1.0 / denom)

    return b, sigma_b, chi2, chi2_red


def regress_intercept(x, y, w):
    """
    Взвешенная линейная регрессия со свободным членом: y = a + b * x.
    Для проверки инструментального нуля.
    """
    sw = np.sum(w)
    swx = np.sum(w * x)
    swy = np.sum(w * y)
    swxx = np.sum(w * x**2)
    swxy = np.sum(w * x * y)

    delta = sw * swxx - swx**2
    if delta == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    a = (swxx * swy - swx * swxy) / delta
    b = (sw * swxy - swx * swy) / delta

    resid = y - (a + b * x)
    chi2 = np.sum(w * resid**2)
    dof = max(len(x) - 2, 1)
    chi2_red = chi2 / dof

    sigma_a = np.sqrt(swxx / delta)
    sigma_b = np.sqrt(sw / delta)

    return a, b, sigma_a, sigma_b, chi2, chi2_red


def compute_bz(x, y, w, mode='origin'):
    """
    Вычисляет Bz, внутреннюю и внешнюю погрешности.
    sigma_ext = sigma_int * sqrt(chi2_red) при chi2_red > 1.
    """
    if mode == 'origin':
        b, sb, chi2, chr_ = regress_origin(x, y, w)
        a, sa = 0.0, 0.0
    else:
        a, b, sa, sb, chi2, chr_ = regress_intercept(x, y, w)

 #   sigma_ext = sb * np.sqrt(chr_) if chr_ > 1.0 else sb
    sigma_ext = sb * np.sqrt(max(chr_, 0.0))
    return {
        'a': float(a),
        'b': float(b),
        'sigma_a': float(sa),
        'sigma_b': float(sb),
        'sigma_int': float(sb),
        'sigma_ext': float(sigma_ext),
        'chi2': float(chi2),
        'chi2_red': float(chr_),
        'dof': int(len(x) - (1 if mode == 'origin' else 2))
    }


def save_stokes_fits(output_path, wl, flux, header_template, ext_name="FLUX"):
    """
    Сохраняет 1D спектр (I, V, N) в FITS с корректным WCS.
    """
    output_path = Path(output_path)
    primary = fits.PrimaryHDU(flux)

    if header_template is not None:
        for card in header_template.cards:
            if card.keyword not in ['SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'EXTEND',
                                    'CTYPE1', 'CUNIT1', 'CRVAL1', 'CRPIX1', 'CDELT1', 'CD1_1']:
                try:
                    primary.header[card.keyword] = (card.value, card.comment)
                except Exception:
                    continue

    wl_step = float(wl[1] - wl[0]) if len(wl) > 1 else 1.0
    primary.header['CTYPE1'] = 'WAVE'
    primary.header['CUNIT1'] = 'Angstrom'
    primary.header['CRVAL1'] = float(wl[0])
    primary.header['CRPIX1'] = 1.0
    primary.header['CDELT1'] = wl_step
    primary.header['CD1_1'] = wl_step
    primary.header['NAXIS1'] = len(flux)

    col_wl = fits.Column(name='WAVELENGTH', format='D', unit='Angstrom', array=wl)
    col_fl = fits.Column(name=ext_name, format='D', array=flux)
    table = fits.BinTableHDU.from_columns([col_wl, col_fl], name='DATA')

    hdul = fits.HDUList([primary, table])
    hdul.writeto(output_path, overwrite=True)
    logger.info(f"  ✓ Сохранен FITS: {output_path.name}")


def plot_bz_diagnostics(ff_s, VI_s, NI_s, wl_s, I_s, resV, resN, w, output_pdf, object_name=""):
    """
    Отрисовывает полный диагностический график по результатам регрессии.
    Сетка 4 строки x 2 колонки:
      gs[0, :] - Регрессия V/I (Bz)
      gs[1, :] - Регрессия N/I (Bz_null)
      gs[2, 0] - Спектр интенсивности I_norm
      gs[2, 1] - Спектр V/I(lambda)
      gs[3, :] - Спектр N/I(lambda) строго под V/I
    """
    fig = plt.figure(figsize=(15, 12))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.2, 1.2, 0.9, 0.9], hspace=0.38, wspace=0.25)

    xx = np.linspace(ff_s.min(), ff_s.max(), 200)
    sig_y = 1.0 / np.sqrt(np.maximum(w, 1e-6))

    # 1. Регрессия V / I
    ax1 = fig.add_subplot(gs[0, :])
    title1 = (
        f"{object_name} | V/I:  B_z = {resV['b']:+.1f} ± {resV['sigma_ext']:.1f} G "
        f"(int: ±{resV['sigma_int']:.1f} G), χ²_red = {resV['chi2_red']:.2f}"
    )
    ax1.set_title(title1, fontsize=12, fontweight='bold')
    ax1.set_xlabel(r'$-4.67\cdot10^{-13}\,g_{\rm eff}\,\lambda^2\,(1/I)\,dI/d\lambda$', fontsize=11)
    ax1.set_ylabel(r'$V/I$', fontsize=11)
    ax1.plot(ff_s, VI_s, 'b.', ms=1.5, alpha=0.5, label='Данные V/I')
    step_pts = max(len(ff_s) // 40, 1)
  #  ax1.errorbar(ff_s[::step_pts], VI_s[::step_pts], yerr=sig_y[::step_pts],
  #               ecolor='gray', elinewidth=0.5, fmt='none', alpha=0.4)
    ax1.plot(xx, resV['a'] + resV['b'] * xx, 'r-', lw=1.5, label=f"Фит (B_z = {resV['b']:+.1f} G,, a = {resV['a']:+.2e})")
    ax1.axhline(0, color='k', linestyle=':', alpha=0.5)
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # 2. Регрессия NULL N / I
    ax2 = fig.add_subplot(gs[1, :])
    nsig = abs(resN['b']) / max(resN['sigma_ext'], 1e-9)
    status_null = "OK (<= 3σ)" if nsig <= 3.0 else "WARNING (> 3σ СИСТЕМАТИКА)"
    title2 = (
        f"NULL:  B_z^null = {resN['b']:+.1f} ± {resN['sigma_ext']:.1f} G, "
        f"χ²_red = {resN['chi2_red']:.2f}, |B_z^null|/σ = {nsig:.2f} [{status_null}]"
    )
    ax2.set_title(title2, fontsize=12, fontweight='bold',
                  color='black' if nsig <= 3.0 else 'red')
    ax2.set_xlabel(r'$-4.67\cdot10^{-13}\,g_{\rm eff}\,\lambda^2\,(1/I)\,dI/d\lambda$', fontsize=11)
    ax2.set_ylabel(r'$N/I$', fontsize=11)
    ax2.plot(ff_s, NI_s, 'g.', ms=1.5, alpha=0.5, label='Данные N/I')
    ax2.plot(xx, resN['a'] + resN['b'] * xx, 'r-', lw=1.5, label=f"Фит NULL (B_z^null = {resN['b']:+.1f} G, , a = {resN['a']:+.2e})")
 #   ax2.axhline(0, color='k', linestyle=':', alpha=0.5)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)

    # 3. Спектр интенсивности I
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.set_title("Нормированная интенсивность I", fontsize=11)
    ax3.set_xlabel(r'$\lambda$ (Å)', fontsize=11)
    ax3.set_ylabel(r'$I_{\rm norm}$', fontsize=11)
    ax3.plot(wl_s, I_s, 'k-', lw=0.7)
    ax3.grid(True, alpha=0.3)

    # 4. Профиль V / I по длине волны
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.set_title("Спектр Стокса V / I", fontsize=11)
    ax4.set_xlabel(r'$\lambda$ (Å)', fontsize=11)
    ax4.set_ylabel(r'$V/I$', fontsize=11)
    ax4.plot(wl_s, VI_s, 'b-', lw=0.7)
    ax4.axhline(0, color='r', linestyle='--', lw=0.8)
    ax4.grid(True, alpha=0.3)

    # 5. Спектр N / I по длине волны (под V/I)
    ax5 = fig.add_subplot(gs[3, :])
    ax5.set_title("Спектр NULL N / I по длине волны", fontsize=11)
    ax5.set_xlabel(r'$\lambda$ (Å)', fontsize=11)
    ax5.set_ylabel(r'$N/I$', fontsize=11)
    ax5.plot(wl_s, NI_s, 'g-', lw=0.7, label='N / I')
    med_N = float(np.median(NI_s))
    sigma_N_local = float(1.4826 * np.median(np.abs(NI_s - med_N)))
    ax5.fill_between(wl_s,
                     med_N - sigma_N_local,
                     med_N + sigma_N_local,
                     color='green', alpha=0.15,
                     label=f'±σ шум (σ={sigma_N_local:.2e})')
   # ax5.axhline(0, color='r', linestyle='--', lw=0.8)
    ax5.legend(loc='upper right')
    ax5.grid(True, alpha=0.3)

    output_pdf = Path(output_pdf)
    plt.savefig(output_pdf, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  ✓ График диагностики сохранен: {output_pdf.name}")


def plot_normalization_and_response(
    wl, P1, P2, cont1, cont2, nP1, nP2, resp_curv, resp_smooth, output_pdf, object_name=""
):
    """
    Отрисовывает отдельный рисунок:
    - Ненормированные P1 и P2 с наложенными кривыми предсказанного континуума.
    - Нормированные nP1 и nP2.
    - Отдельным субплотом - аппаратную функцию отклика response_curve и сглаженный сплайн.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

    # 1. Исходные P1 и P2 + континуум
    ax1.set_title(f"{object_name} | Ненормированные каналы P1, P2 и предсказанный континуум", fontsize=12, fontweight='bold')
    ax1.plot(wl, P1, color='tab:blue', lw=0.8, alpha=0.85, label='P1 (f_par)')
    ax1.plot(wl, cont1, color='darkblue', lw=1.8, linestyle='--', label='Континуум C1')
    ax1.plot(wl, P2, color='tab:orange', lw=0.8, alpha=0.85, label='P2 (f_perp)')
    ax1.plot(wl, cont2, color='darkred', lw=1.8, linestyle='--', label='Континуум C2')
    ax1.set_ylabel('Поток (ADU)', fontsize=11)
    ax1.legend(loc='upper right', ncol=2)
    ax1.grid(True, alpha=0.3)

    # 2. Нормированные каналы nP1 и nP2
    ax2.set_title("Нормированные каналы nP1 = P1/C1 и nP2 = P2/C2", fontsize=12, fontweight='bold')
    ax2.plot(wl, nP1, color='tab:blue', lw=0.8, alpha=0.8, label='nP1')
    ax2.plot(wl, nP2, color='tab:orange', lw=0.8, alpha=0.8, label='nP2')
    ax2.axhline(1.0, color='black', linestyle=':', lw=1.0)
    ax2.set_ylabel('Нормированный поток', fontsize=11)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    # 3. Response Curve: сырая и сглаженная
    ax3.set_title("Аппаратная функция отклика (Response Curve = g(λ) = G1/G2)", fontsize=12, fontweight='bold')
    ax3.plot(wl, resp_curv, color='gray', lw=0.6, alpha=0.45, label='Сырая resp_curv')
    ax3.plot(wl, resp_smooth, color='tab:purple', lw=2.0, label='Сглаженный сплайн g(λ)')
    mean_rc = float(np.median(resp_smooth))
    ax3.axhline(mean_rc, color='red', linestyle='--', lw=1.0, label=f'Медиана = {mean_rc:.4f}')
    ax3.set_xlabel('Длина волны (Å)', fontsize=11)
    ax3.set_ylabel('Отношение G1 / G2', fontsize=11)
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)

    output_pdf = Path(output_pdf)
    plt.tight_layout()
    plt.savefig(output_pdf, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  ✓ График нормировки и отклика сохранен: {output_pdf.name}")


def plot_bz_histograms(ff_s, VI_s, output_pdf, object_name=""):
    """
    Отрисовывает гистограммы распределения V/I и field factor.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    nb = 25 if len(VI_s) > 100 else 15

    # V/I гистограмма
    ax1.set_title(f"{object_name} | Распределение V/I")
    ax1.set_xlabel(r'$V/I$')
    ax1.set_ylabel('Плотность вероятности')
    nn1, bins1, _ = ax1.hist(VI_s, bins=nb, density=True, alpha=0.7, color='steelblue')
    mu1, std1 = np.mean(VI_s), np.std(VI_s, ddof=1)
    x_axis1 = np.linspace(bins1.min(), bins1.max(), 200)
    ax1.plot(x_axis1, norm.pdf(x_axis1, mu1, std1), 'r--', lw=2, label=f'Гауссиан\nμ={mu1:.2e}\nσ={std1:.2e}')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # Field factor гистограмма
    ax2.set_title(f"{object_name} | Распределение field factor x")
    ax2.set_xlabel(r'field factor $x$')
    ax2.set_ylabel('Плотность вероятности')
    nn2, bins2, _ = ax2.hist(ff_s, bins=nb, density=True, alpha=0.7, color='darkseagreen')
    mu2, std2 = np.mean(ff_s), np.std(ff_s, ddof=1)
    x_axis2 = np.linspace(bins2.min(), bins2.max(), 200)
    ax2.plot(x_axis2, norm.pdf(x_axis2, mu2, std2), 'r--', lw=2, label=f'Гауссиан\nμ={mu2:.2e}\nσ={std2:.2e}')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_pdf = Path(output_pdf)
    plt.savefig(output_pdf, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"  ✓ Гистограммы сохранены: {output_pdf.name}")


def measure_magnetic_field_pair(
    frame1_files,
    frame2_files,
    output_dir,
    object_name="Target",
    config=None
):
    """
    Основная процедура измерения магнитного поля для пары экспозиций.
    """
    if config is None:
        config = {}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    g_eff = config.get('g_eff', 1.23)
    savgol_win = config.get('savgol_window', 11)
    savgol_order = config.get('savgol_order', 3)
    norm_order = config.get('norm_order', 5)
    norm_iter = config.get('norm_iter', 5)
    norm_low = config.get('norm_low_rej', 2.0)
    norm_high = config.get('norm_high_rej', 3.0)
    wlb = config.get('wlb', 4400.0)
    wlr = config.get('wlr', 4940.0)
    interactive = config.get('interactive', False)
    save_plots = config.get('save_plots', True)

    logger.info("\n" + "=" * 80)
    logger.info(f"ИЗМЕРЕНИЕ МАГНИТНОГО ПОЛЯ: {object_name}")
    logger.info(f"  Кадр 1: {frame1_files[0].name}, {frame1_files[1].name}")
    logger.info(f"  Кадр 2: {frame2_files[0].name}, {frame2_files[1].name}")
    logger.info("=" * 80)

    # 1. Загрузка 4 спектров
    w11, r11, e11, h11 = load_barycorr_vector(frame1_files[0])
    w12, r12, e12, _ = load_barycorr_vector(frame1_files[1])
    w21, r21, e21, _ = load_barycorr_vector(frame2_files[0])
    w22, r22, e22, _ = load_barycorr_vector(frame2_files[1])

    # 2. Приведение к единой общей сетке
    common_wl, [i11, i12, i21, i22], [err11, err12, err21, err22] = put_on_common_grid(
        [w11, w12, w21, w22],
        [r11, r12, r21, r22],
        [e11, e12, e21, e22]
    )

    # 3. Балансировка каналов через сглаженную кривую аппаратного отклика (response curve)
    resp_curv = 0.5 * (i11 / np.maximum(i12, 1e-6) + i21 / np.maximum(i22, 1e-6))
    
    # Проверка конечности кривой отклика
    if not np.all(np.isfinite(resp_curv)):
        valid_rc = np.flatnonzero(np.isfinite(resp_curv))
        if len(valid_rc) > 0:
            resp_curv = np.interp(np.arange(len(resp_curv)), valid_rc, resp_curv[valid_rc])
        else:
            resp_curv = np.ones_like(resp_curv)

    # Сглаживание сплайном (убираем пуассоновский шум и узкие спектральные линии)
    spl_lam = config.get('spline_lam', 1e5)
    spl = make_smoothing_spline(common_wl, resp_curv, lam=spl_lam)
    g_spl = spl(common_wl)
    
    # Калибровка нижнего луча (приведение чувствительности G2 к G1)
    i12_cal = i12 * g_spl
    i22_cal = i22 * g_spl

    # 4. Поляриметрические комбинации Баньюло
    P1 = (i11 + i22_cal) / 2.0
    P2 = (i12_cal + i21) / 2.0
    I_total = (P1 + P2) / 2.0
    V = P1 - P2
   # N_bag = (i11 + i12_cal - i21 - i22_cal) / 2.0  # формальный инструментальный сдвиг по двум кадрам
    N_bag = 0.5 * ((i11 - i12_cal) / (i11 + i12_cal)
                - (i22_cal - i21) / (i22_cal + i21)) # Нуль-спектра из Bagnulo 2012

    # Оценка шума, смещения нуля и чувствительности по Null-профилю
    ratio_NI = N_bag / np.maximum(I_total, 1e-6)
    null_bias = float(np.mean(ratio_NI))
    pol_sigma = float(np.std(ratio_NI))
    pol_snr = float(1.0 / max(pol_sigma, 1e-12))
    logger.info(f"  Поляриметрическая чувствительность: σ(N/I) = {pol_sigma:.2e}, S/N_pol = {pol_snr:.0f}, Null_bias = {null_bias:+.2e}")

    # 5. Нормировка континуума
    if interactive:
        nP1, cont1, _, excl_regions = interactive_normalize(
            common_wl, P1, order=norm_order, niter=norm_iter,
            low_rej=norm_low, high_rej=norm_high, title=f"{object_name} - Канал P1"
        )
        nP2, cont2, _, _ = interactive_normalize(
            common_wl, P2, order=norm_order, niter=norm_iter,
            low_rej=norm_low, high_rej=norm_high, title=f"{object_name} - Канал P2",
            excluded_regions=excl_regions
        )
    else:
        nP1, cont1, _ = normalize_iraf(
            common_wl, P1, order=norm_order, niter=norm_iter,
            low_rej=norm_low, high_rej=norm_high
        )
        nP2, cont2, _ = normalize_iraf(
            common_wl, P2, order=norm_order, niter=norm_iter,
            low_rej=norm_low, high_rej=norm_high
        )

    C = (cont1 + cont2) / 2.0
    I_norm = (nP1 + nP2) / 2.0
    V_over_I = (nP1 - nP2) / (nP1 + nP2)
#    N_over_I = N_bag / (I_total)
    N_over_I = N_bag 

    # 6. Производная dI/dlambda (Savitzky-Golay)
    # dwl = float(np.median(np.diff(common_wl)))
    # win = min(savgol_win, (len(I_norm) // 5) | 1)
    # if win >= savgol_order + 2:
    #     dI = savgol_filter(I_norm, win, savgol_order, deriv=1, delta=dwl)
    # else:
    #     dI = np.gradient(I_norm, common_wl)

    tck = interpolate.splrep(common_wl, I_norm, s=0)
    dI = interpolate.splev(common_wl, tck, der=1)

    # 7. Вычисление field factor x
    fieldfactor = CONST_ZEEMAN * g_eff * (common_wl**2) * (dI / I_norm)

    # 8. Выбор рабочего диапазона длин волн
    
    sel = (common_wl >= wlb) & (common_wl <= wlr)  & np.isfinite(V_over_I) # & (I_norm > 0.05)
    wl_s = common_wl[sel]
    I_s = I_norm[sel]
    ff_s = fieldfactor[sel]
    VI_s = V_over_I[sel]
    NI_s = N_over_I[sel]
    Itot_s = I_total[sel]

#если смещение PVPV​ вызвано кросс-током от линейной поляризации (или истинной круговой поляризацией континуума), то N-профиль всё равно будет колебаться около нуля. Если же смещение вызвано непостоянным отношением пропусканий h=h⊥/h∥h=h⊥/h∥, то это смещение проявится и в N-профиле

    
    sigma_N = 1.4826 * np.median(np.abs(NI_s - np.median(NI_s)))  # робастная оценка
    mask_clip = np.abs(NI_s - np.median(NI_s)) < 3.0 * sigma_N

    wl_s, I_s, ff_s, VI_s, NI_s, Itot_s = wl_s[mask_clip], I_s[mask_clip], ff_s[mask_clip], VI_s[mask_clip], NI_s[mask_clip], Itot_s[mask_clip]

    # Веса для регрессии пропорциональны потоку I
 #   weights = np.maximum(Itot_s, 1.0)
    weights = np.ones_like(Itot_s) # убрал для тестов

    # 9. Линейная регрессия для Bz и Null-профиля
   # resV = compute_bz(ff_s, VI_s, weights, mode='origin')
    resV = compute_bz(ff_s, VI_s, weights, mode='with_intercept')
  #  resVi = compute_bz(ff_s, VI_s, weights, mode='with_intercept')
    resVi = resV
  #  resN = compute_bz(ff_s, NI_s, weights, mode='origin')
    resN = compute_bz(ff_s, NI_s, weights, mode='with_intercept')
  #  resN = compute_bz(ff_s, NI_s, 4.0 * weights, mode='with_intercept')

    nsig = abs(resN['b']) / max(resN['sigma_ext'], 1e-9)

    logger.info("=== РЕЗУЛЬТАТЫ ИЗМЕРЕНИЯ B_z ===")
    logger.info(f"  Объект        : {object_name}")
    logger.info(f"  B_z           : {resV['b']:+.1f} ± {resV['sigma_ext']:.1f} G")
    logger.info(f"  σ_int (внутр.): ±{resV['sigma_int']:.1f} G")
    logger.info(f"  χ²_red        : {resV['chi2_red']:.3f} (dof={resV['dof']})")
   # logger.info(f"  [Контроль a]  : a={resVi['a']:.2e}, B_z={resVi['b']:+.1f} G")
    logger.info("=== NULL ДИАГНОСТИКА ===")
    logger.info(f"  B_z^null      : {resN['b']:+.1f} ± {resN['sigma_ext']:.1f} G")
    logger.info(f"  a_null        : {resN['a']:+.3e} ± {resN['sigma_a']:.3e}")
    logger.info(f"  χ²_red (null) : {resN['chi2_red']:.3f}")
    logger.info(f"  |B_z^null|/σ  : {nsig:.2f}")
    if nsig > 3.0:
        logger.warning("  ⚠️ ВНИМАНИЕ: Сигнал в NULL превышает 3σ! Вероятны систематические ошибки.")
    else:
        logger.info("  ✓ NULL совместим с нулём (систематика отсутствует).")

    resid_N = NI_s - (resN['a'] + resN['b'] * ff_s)
    # нормированная автокорреляция на лаге 1, 2, 5, 10
    for lag in [1, 2, 5, 10, 20]:
        c = np.corrcoef(resid_N[:-lag], resid_N[lag:])[0, 1]
        logger.info(f"  autocorr(N, lag={lag}): {c:+.3f}")

    # 10. Сохранение FITS файлов спектров
    stem_base = f"{object_name.replace(' ', '_')}_{frame1_files[0].stem.split('_')[0]}"

    save_stokes_fits(output_dir / f"{stem_base}_I.fits", common_wl, I_total / C, h11, ext_name="I")
    save_stokes_fits(output_dir / f"{stem_base}_V.fits", common_wl, V / C, h11, ext_name="V")
    save_stokes_fits(output_dir / f"{stem_base}_N.fits", common_wl, N_bag / C, h11, ext_name="N")
    save_stokes_fits(output_dir / f"{stem_base}_C.fits", common_wl, C, h11, ext_name="CONTINUUM")
    # Ненормированные суммированные спектры
    save_stokes_fits(output_dir / f"{stem_base}_1.fits", common_wl, P1, h11, ext_name="P1_RAW")
    save_stokes_fits(output_dir / f"{stem_base}_2.fits", common_wl, P2, h11, ext_name="P2_RAW")
    # Нормированные спектры с префиксом n
    save_stokes_fits(output_dir / f"n{stem_base}_1.fits", common_wl, nP1, h11, ext_name="P1_NORM")
    save_stokes_fits(output_dir / f"n{stem_base}_2.fits", common_wl, nP2, h11, ext_name="P2_NORM")

    # 11. Построение и сохранение графиков
    if save_plots:
        pdf_diag = output_dir / f"{stem_base}_Bz_diagnostic.pdf"
        plot_bz_diagnostics(ff_s, VI_s, NI_s, wl_s, I_s, resV, resN, weights, pdf_diag, object_name)

        pdf_norm = output_dir / f"{stem_base}_normalization_response.pdf"
        plot_normalization_and_response(common_wl, P1, P2, cont1, cont2, nP1, nP2, resp_curv, g_spl, pdf_norm, object_name)

        pdf_hist = output_dir / f"{stem_base}_Bz_histograms.pdf"
        plot_bz_histograms(ff_s, VI_s, pdf_hist, object_name)

    # 12. Сохранение числовых результатов
    summary = {
        'object': object_name,
        'frame1': [frame1_files[0].name, frame1_files[1].name],
        'frame2': [frame2_files[0].name, frame2_files[1].name],
        'bz_gauss': resV['b'],
        'sigma_ext': resV['sigma_ext'],
        'sigma_int': resV['sigma_int'],
        'chi2_red': resV['chi2_red'],
        'bz_null': resN['b'],
        'sigma_null': resN['sigma_ext'],
        'chi2_red_null': resN['chi2_red'],
        'null_significance': nsig,
        'null_ok': bool(nsig <= 3.0),
        'null_bias': null_bias,
        'pol_sigma': pol_sigma,
        'pol_snr': pol_snr,

        'wlb': wlb,
        'wlr': wlr,
        'n_points': int(len(wl_s))
    }

    json_path = output_dir / f"{stem_base}_Bz_result.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Измерение продольного магнитного поля Bz по спектрополяриметрии"
    )
    parser.add_argument("f11", help="Кадр 1, луч 1 (*_barycorr_1.fits)")
    parser.add_argument("f12", help="Кадр 1, луч 2 (*_barycorr_2.fits)")
    parser.add_argument("f21", help="Кадр 2, луч 1 (*_barycorr_1.fits)")
    parser.add_argument("f22", help="Кадр 2, луч 2 (*_barycorr_2.fits)")
    parser.add_argument("--output-dir", default="./Bz_RESULTS", help="Папка для сохранения")
    parser.add_argument("--object", default="Target", help="Имя объекта")
    parser.add_argument("--interactive", action="store_true", help="Интерактивная подгонка континуума")
    parser.add_argument("--geff", type=float, default=1.23, help="Эффективный фактор Ланде (по умолчанию: 1.23)")
    parser.add_argument("--wlb", type=float, default=4400.0, help="Синяя граница диапазона (Å)")
    parser.add_argument("--wlr", type=float, default=4940.0, help="Красная граница диапазона (Å)")

    args = parser.parse_args()

    cfg = {
        'interactive': args.interactive,
        'g_eff': args.geff,
        'wlb': args.wlb,
        'wlr': args.wlr,
        'save_plots': True
    }

    measure_magnetic_field_pair(
        frame1_files=[Path(args.f11), Path(args.f12)],
        frame2_files=[Path(args.f21), Path(args.f22)],
        output_dir=Path(args.output_dir),
        object_name=args.object,
        config=cfg
    )


if __name__ == '__main__':
    main()
