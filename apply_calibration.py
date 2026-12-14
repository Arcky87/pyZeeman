#!/usr/bin/env python3
"""
apply_calibration.py - Применение дисперсионной калибровки к спектрам

Основной режим:
  apply_calibration_linearized - извлечение срезов с немедленной линеаризацией
  каждого среза на единую физическую линейную сетку кадра (вычисленную из полиномов ThAr).
  Все 14 срезов получают одинаковые CRVAL1, CDELT1 и число точек.

Legacy режим:
  apply_calibration_native_legacy - сохранение в нативной нелинейной сетке пикселей
  детектора с полиномиальными коэффициентами (закомментирован с инструкцией).
"""

import matplotlib.pyplot as plt
import numpy as np
import argparse
from pathlib import Path
import json
from astropy.io import fits
import spectres

from extract_order_spectrum import extract_order_summed, load_trace_data


def load_json_file(file_path):
    """Загружает JSON файл"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Ошибка при чтении файла '{file_path}': {e}")
        return None


def compute_frame_linear_grid(slices_dict, n_pixels=4600):
    """
    Вычисляет единую строго общую линейную сетку кадра на основе моделей срезов.
    
    Шаг сетки CDELT1 вычисляется динамически из калибровки:
      берется минимальный медианный шаг дисперсии среди всех срезов (Вариант 2).
    Диапазон [lambda_min, lambda_max] вычисляется как строгое пересечение всех срезов
    с защитным отступом в 0.5 * CDELT1 для предотвращения краевых NaN при передискретизации.
    """
    x_coords = np.arange(n_pixels, dtype=np.float64)
    slice_steps = []
    starts = []
    ends = []

    for sdata in slices_dict.values():
        model = np.poly1d(sdata['model'])
        w_curve = model(x_coords)
        starts.append(float(w_curve[0]))
        ends.append(float(w_curve[-1]))
        slice_steps.append(float(np.median(np.diff(w_curve))))

    # Шаг дисперсии из калибровки кадра
    cdelt1 = float(np.min(slice_steps))

    # Границы строгого пересечения всех срезов с защитным отступом
    margin = cdelt1 * 0.5
    start_wl = max(starts) + margin
    end_wl = min(ends) - margin

    if start_wl >= end_wl:
        raise ValueError(f"Невозможно построить сетку пересечения: start ({start_wl:.2f} Å) >= end ({end_wl:.2f} Å)")

    n_pts = int(np.floor((end_wl - start_wl) / cdelt1)) + 1
    common_grid = start_wl + np.arange(n_pts, dtype=np.float64) * cdelt1

    return common_grid, cdelt1


def save_spectrum_linear(spectrum_data, output_file, common_grid, cdelt1, original_header=None):
    """
    Сохраняет линеаризованный срез в стандартный 1D FITS с линейным WCS.
    """
    primary = fits.PrimaryHDU(spectrum_data['flux'].astype(np.float32))

    if original_header:
        for key in original_header:
            if key not in ['SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'EXTEND']:
                try:
                    primary.header[key] = original_header[key]
                except Exception:
                    pass

    # Линейный WCS стандарт
    primary.header['CTYPE1'] = 'WAVE'
    primary.header['CUNIT1'] = 'Angstrom'
    primary.header['DISPTYPE'] = 'LINEAR'
    primary.header['CRVAL1'] = common_grid[0]
    primary.header['CDELT1'] = cdelt1
    primary.header['CD1_1'] = cdelt1
    primary.header['CRPIX1'] = 1.0
    primary.header['WAVEMIN'] = common_grid[0]
    primary.header['WAVEMAX'] = common_grid[-1]
    primary.header['CAL_RMS'] = (spectrum_data.get('rms', 0.0), 'RMS of calibration (Angstrom)')

    # Таблица для полной совместимости со скриптами анализа
    col_wave = fits.Column(name='WAVELENGTH', format='D', unit='Angstrom', array=common_grid)
    col_flux = fits.Column(name='FLUX', format='D', unit='ADU', array=spectrum_data['flux'])
    col_err = fits.Column(name='ERROR', format='D', unit='ADU', array=spectrum_data['error'])

    table = fits.BinTableHDU.from_columns([col_wave, col_flux, col_err], name='WAVELENGTH')

    hdul = fits.HDUList([primary, table])
    hdul.writeto(output_file, overwrite=True)



def apply_calibration_linearized(
    science_file: Path,
    trace_file: Path,
    calibration_file: Path,
    output_dir: Path = None,
    gain: float = 2.78,
    ron_e: float = 5.6
):
    """
    Применяет дисперсионную калибровку к кадру с немедленной линеаризацией
    каждого среза на единую линейную сетку кадра (вычисленную из ThAr).
    """
    print("=" * 80)
    print("ПРИМЕНЕНИЕ КАЛИБРОВКИ (ЛИНЕАРИЗАЦИЯ КАЖДОГО СРЕЗА)")
    print("=" * 80)

    with fits.open(science_file) as hdul:
        science_data = hdul[0].data
        header = hdul[0].header

    trace_data = load_trace_data(trace_file)
    calibration = load_json_file(calibration_file)

    if not trace_data or not calibration:
        print("Ошибка загрузки данных")
        return None

    if 'slices' in calibration:
        print(f"Калибровка ThAr: {calibration.get('thar_file', 'unknown')}")
        slices = calibration['slices']
    elif 'model' in calibration:
        slices = {str(calibration['order_num']): calibration}
    else:
        print("Неизвестный формат калибровки")
        return None

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Вычисляем общую линейную сетку для всех 14 срезов этого кадра
    n_pixels = science_data.shape[1]
    common_grid, cdelt1 = compute_frame_linear_grid(slices, n_pixels=n_pixels)
    print(f"Единая линейная сетка кадра: {len(common_grid)} точек")
    print(f"Диапазон: {common_grid[0]:.4f} - {common_grid[-1]:.4f} Å")
    print(f"Шаг дисперсии (CDELT1, из калибровки): {cdelt1:.6f} Å/px")

    results = {}

    for order_str in sorted(slices.keys(), key=lambda x: int(x)):
        order_num = int(order_str)
        slice_calib = slices[order_str]

        # 1. Экстракция среза по трассировке
        x_pixels, flux_raw = extract_order_summed(science_data, trace_data, order_num)
        if x_pixels is None:
            print(f"  ! Срез {order_num:2d}: не удалось извлечь, пропуск")
            continue

        # 2. Вычисление нативной шкалы длин волн среза по полиному
        model = np.poly1d(slice_calib['model'])
        native_wavelengths = model(x_pixels)

        # Ошибки измерений
        error_adu = np.sqrt(np.maximum(flux_raw, 1e-6) * gain + ron_e**2) / gain

        # 3. Линеаризация среза на общую сетку кадра с сохранением потока
        res_flux, res_err = spectres.spectres(
            new_wavs=common_grid,
            spec_wavs=native_wavelengths,
            spec_fluxes=flux_raw,
            spec_errs=error_adu,
            fill=np.nan,
            verbose=False
        )

        # Защита от краевых NaN (линейная интерполяция)
        nan_mask = ~np.isfinite(res_flux)
        if np.any(nan_mask):
            valid_idx = np.flatnonzero(~nan_mask)
            if len(valid_idx) > 0:
                res_flux[nan_mask] = np.interp(np.flatnonzero(nan_mask), valid_idx, res_flux[valid_idx])
        nan_err = ~np.isfinite(res_err)
        if np.any(nan_err):
            valid_err = np.flatnonzero(~nan_err)
            if len(valid_err) > 0:
                res_err[nan_err] = np.interp(np.flatnonzero(nan_err), valid_err, res_err[valid_err])

        results[order_num] = {
            'wavelength': common_grid,
            'flux': res_flux,
            'error': res_err,
            'model_coeffs': slice_calib['model'],
            'rms': slice_calib.get('rms_angstrom', 0.0),
            'cdelt1': cdelt1
        }

        # Сохранение линеаризованного среза в FITS
        if output_dir:
            out_file = output_dir / f"{science_file.stem}_order_{order_num:02d}.fits"
            save_spectrum_linear(
                results[order_num],
                out_file,
                common_grid=common_grid,
                cdelt1=cdelt1,
                original_header=header
            )

        print(f"  ✓ Срез {order_num:2d}: {len(common_grid)} точек, RMS={slice_calib.get('rms_angstrom', 0.0):.4f} Å")

    print(f"\n✓ Успешно откалибровано и линеаризовано срезов: {len(results)}")
    if output_dir:
        print(f"  Сохранено в: {output_dir}")

    return results


# Основной переключатель режима калибровки
apply_calibration = apply_calibration_linearized
apply_calibration_native = apply_calibration_linearized

save_spectrum_native = save_spectrum_linear  # Для обратной совместимости


# =============================================================================
# LEGACY РЕЖИМ (НА ВЕРСИЮ С НАТИВНОЙ ПОЛИНОМИАЛЬНОЙ СЕТКОЙ БЕЗ ЛИНЕАРИЗАЦИИ)
# =============================================================================
# Чтобы вернуться к старому режиму сохранения нелинейных срезов:
# 1. Раскомментируйте функцию apply_calibration_native_legacy ниже
# 2. Установите: apply_calibration_native = apply_calibration_native_legacy
#
# def apply_calibration_native_legacy(
#     science_file: Path,
#     trace_file: Path,
#     calibration_file: Path,
#     output_dir: Path = None,
#     gain: float = 2.78,
#     ron_e: float = 5.6
# ):
#     ...
#     (исходный код с полиномиальным заголовком и таблицей WAVELENGTH)
# =============================================================================



def visualize_calibrated_spectra(calibrated_data, output_file, title=""):
    """
    Визуализирует все откалиброванные спектры на ОДНОМ графике
    
    Все 14 срезов наложены друг на друга с разными цветами
    """
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    
    # Цветовая карта для 14 срезов
    colors = plt.cm.tab20(np.linspace(0, 1, 14))
    
    # Если передан dict, сортируем по номеру среза
    if isinstance(calibrated_data, dict):
        order_nums = sorted(calibrated_data.keys())
    else:
        order_nums = range(1, 15)
    
    # Найти глобальные мин/макс для осей
    all_wavelengths = []
    all_fluxes = []
    
    for order_num in order_nums:
        if order_num in calibrated_data:
            data = calibrated_data[order_num]
            all_wavelengths.extend(data['wavelength'])
            all_fluxes.extend(data['flux'])
    
    # Нарисовать все спектры
    for i, order_num in enumerate(order_nums):
        if order_num not in calibrated_data:
            continue
        
        data = calibrated_data[order_num]
        
        # Рисуем спектр
        label = f'Срез {order_num}'
        if 'rms' in data and data['rms'] > 0:
            label += f' (RMS={data["rms"]:.3f} Å)'
        
        ax.plot(data['wavelength'], data['flux'], 
               color=colors[i], lw=0.8, alpha=1.0, label=label)
    
    ax.set_xlabel('Длина волны (Å)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Поток (ADU)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle=':')
    
    if title:
        ax.set_title(title, fontsize=16, fontweight='bold')
    else:
        ax.set_title('Откалиброванные спектры всех срезов (нативная сетка)',
                    fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    
    # Сохранение: векторный формат (PDF/SVG) или растровый (PNG)
    # Определяется автоматически по расширению файла
    output_path = Path(output_file)
    if output_path.suffix.lower() in ['.pdf', '.svg']:
        plt.savefig(output_file, bbox_inches='tight')
    else:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
    
    plt.close()
    
    print(f"\n✓ Визуализация сохранена: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Применяет дисперсионную калибровку к спектрам"
    )
    parser.add_argument("science_fits", help="Путь к научному FITS-файлу")
    parser.add_argument("trace_file", help="Путь к JSON-файлу с трассировкой")
    parser.add_argument("calibration", help="Путь к JSON-файлу с калибровкой")
    parser.add_argument("--output-dir", default=None,
                       help="Директория для сохранения FITS")
    parser.add_argument("--visualize", help="Создать визуализацию (PNG файл)")
    parser.add_argument("--gain", type=float, default=2.78,
                       help="Gain детектора (e-/ADU)")
    parser.add_argument("--ron", type=float, default=5.6,
                       help="Read-out noise (e-)")
    
    args = parser.parse_args()
    
    # Применить калибровку
    output_dir = Path(args.output_dir) if args.output_dir else None
    
    results = apply_calibration_native(
        science_file=Path(args.science_fits),
        trace_file=Path(args.trace_file),
        calibration_file=Path(args.calibration),
        output_dir=output_dir,
        gain=args.gain,
        ron_e=args.ron
    )
    
    if not results:
        print("Ошибка: калибровка не выполнена")
        return
    
    # Визуализация
    if args.visualize:
        sci_name = Path(args.science_fits).stem
        visualize_calibrated_spectra(
            calibrated_data=results,
            output_file=Path(args.visualize),
            title=f'Откалиброванный спектр: {sci_name}'
        )
    
    print("\n" + "="*80)
    print("ГОТОВО!")
    print("="*80)


if __name__ == '__main__':
    main()
