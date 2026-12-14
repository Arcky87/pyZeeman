#!/usr/bin/env python3
"""
combine_orders.py - Объединение спектральных порядков для поляриметрии

Объединяет 7 верхних и 7 нижних срезов в два вектора на линейной сетке λ
"""

import numpy as np
import argparse
from pathlib import Path
from astropy.io import fits
import spectres
import logging


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_slice_spectrum(path):
    """
    Загружает срез из FITS файла.
    """
    with fits.open(path) as hdul:
        table_data = hdul['WAVELENGTH'].data
        return {
            'wavelengths': np.ascontiguousarray(table_data['WAVELENGTH'], dtype=np.float64),
            'flux': np.ascontiguousarray(table_data['FLUX'], dtype=np.float64),
            'error': np.ascontiguousarray(table_data['ERROR'], dtype=np.float64),
            'header': hdul[0].header.copy()
        }


def compute_strict_common_grid(all_spectra, min_step_limit=0.0001):
    """
    Вычисляет строго единую равномерную линейную сетку длин волн
    как строгое пересечение (strict intersection) всех срезов.
    """
    mins = [spec['wavelengths'][0] for spec in all_spectra]
    maxs = [spec['wavelengths'][-1] for spec in all_spectra]
    
    common_min = max(mins)
    common_max = min(maxs)
    
    if common_min >= common_max:
        raise ValueError(
            f"Невозможно построить сетку пересечения: common_min ({common_min:.2f} Å) >= "
            f"common_max ({common_max:.2f} Å)"
        )
    
    # Шаг сетки: берем минимальный медианный шаг по всем срезам (сохранение нативного разрешения)
    slice_steps = [np.median(np.diff(spec['wavelengths'])) for spec in all_spectra]
    grid_step = max(float(np.min(slice_steps)), min_step_limit)
    
    # Чтобы bin-edges в spectres гарантированно попадали внутрь диапазонов всех срезов
    # и не возникали граничные NaN из-за округления полушага bin-edge,
    # добавляем защитный отступ в 0.5 шага сетки с обоих концов.
    margin = grid_step * 0.5
    start_wl = common_min + margin
    end_wl = common_max - margin
    
    # Количество узлов сетки
    n_pts = int(np.floor((end_wl - start_wl) / grid_step)) + 1
    common_grid = start_wl + np.arange(n_pts, dtype=np.float64) * grid_step
    
    logger.info(f"Общая сетка пересечения: {len(common_grid)} точек")
    logger.info(f"Диапазон: {common_grid[0]:.4f} - {common_grid[-1]:.4f} Å (строго внутри всех срезов)")
    logger.info(f"Шаг сетки CDELT1: {grid_step:.6f} Å")
    
    return common_grid


def sum_group_to_grid(spectra, target_grid, method='simple'):
    """
    Ресэмплирует группу срезов на целевую равномерную сетку и суммирует потоки.
    Если срезы уже линеаризованы на эту же сетку (новый режим apply_calibration_linearized),
    повторная передискретизация пропускается для предотвращения размытия линий.
    """
    resampled_fluxes = []
    resampled_errors = []
    
    for i, spec in enumerate(spectra):
        # Если сетка среза уже совпадает с целевой, берем напрямую без потерь на повторную интерполяцию
        if len(spec['wavelengths']) == len(target_grid) and np.allclose(spec['wavelengths'], target_grid, atol=1e-5):
            res_flux = np.array(spec['flux'], dtype=np.float64, copy=True)
            res_err = np.array(spec['error'], dtype=np.float64, copy=True)
        else:
            res_flux, res_err = spectres.spectres(
                new_wavs=target_grid,
                spec_wavs=spec['wavelengths'],
                spec_fluxes=spec['flux'],
                spec_errs=spec['error'],
                fill=np.nan,
                verbose=False
            )
        resampled_fluxes.append(res_flux)
        resampled_errors.append(res_err)
    
    resampled_fluxes = np.array(resampled_fluxes)
    resampled_errors = np.array(resampled_errors)
    
    if method == 'weighted':
        weights = 1.0 / np.maximum(resampled_errors**2, 1e-10)
        total_weight = np.sum(weights, axis=0)
        result_flux = np.sum(resampled_fluxes * weights, axis=0) / total_weight
        result_error = 1.0 / np.sqrt(np.maximum(total_weight, 1e-10))
    else:
        # Простое суммирование потоков всех срезов луча
        result_flux = np.sum(resampled_fluxes, axis=0)
        # Ошибка суммы независимых измерений: sqrt(sum(σ_i^2))
        result_error = np.sqrt(np.sum(resampled_errors**2, axis=0))
    
    # Гарантия отсутствия краевых NaN в финальном векторе
    nan_mask = ~np.isfinite(result_flux)
    if np.any(nan_mask):
        valid = np.flatnonzero(~nan_mask)
        if len(valid) > 0:
            result_flux[nan_mask] = np.interp(np.flatnonzero(nan_mask), valid, result_flux[valid])
    nan_err_mask = ~np.isfinite(result_error)
    if np.any(nan_err_mask):
        valid_err = np.flatnonzero(~nan_err_mask)
        if len(valid_err) > 0:
            result_error[nan_err_mask] = np.interp(np.flatnonzero(nan_err_mask), valid_err, result_error[valid_err])

    return {
        'wavelengths': target_grid,
        'flux': result_flux,
        'error': result_error,
        'header': spectra[0]['header']
    }


def sum_spectra_irregular(spectrum_paths, min_step_limit=0.0001, method='simple', common_grid=None):
    """
    Суммирует спектры. Если common_grid передан, использует его.
    Если нет, вычисляет сетку строгого пересечения переданных спектров.
    """
    spectra = [load_slice_spectrum(p) for p in spectrum_paths]
    if common_grid is None:
        common_grid = compute_strict_common_grid(spectra, min_step_limit)
    return sum_group_to_grid(spectra, common_grid, method=method)


def create_uniform_grid(spectra, min_step_limit=0.0001):
    return compute_strict_common_grid(spectra, min_step_limit)


def weighted_sum_irregular(spectra, combined_wl):
    return sum_group_to_grid(spectra, combined_wl, method='weighted')


def simple_sum_irregular(spectra, combined_wl):
    return sum_group_to_grid(spectra, combined_wl, method='simple')

def create_polarimetry_vectors(
    calibrated_dir: Path,
    output_base: Path,
    upper_orders=[1, 2, 3, 4, 5, 6, 7],
    lower_orders=[8, 9, 10, 11, 12, 13, 14],
    method='simple'
):
    """
    Создаёт два вектора на ЕДИНОЙ строго общей линейной сетке λ для поляриметрии.
    
    Алгоритм:
    1. Загружает все доступные срезы (верхние и нижние).
    2. Вычисляет единую линейную сетку λ как строгое пересечение ВСЕХ 14 срезов.
    3. Ресэмплирует верхние срезы (1-7) на эту общую сетку и суммирует → вектор *_1.fits.
    4. Ресэмплирует нижние срезы (8-14) на ЭТУ ЖЕ САМУЮ сетку и суммирует → вектор *_2.fits.
    5. Записывает оба вектора в FITS с идентичными WCS (CRVAL1, CDELT1, CRPIX1=1.0, NAXIS1).
    """
    output_base = Path(output_base)
    calibrated_dir = Path(calibrated_dir)
    
    print("=" * 80)
    print("ОБЪЕДИНЕНИЕ СРЕЗОВ (ЕДИНАЯ ЛИНЕЙНАЯ СЕТКА ПЕРЕСЕЧЕНИЯ)")
    print("=" * 80)
    
    # 1. Собрать пути к файлам для каждой группы
    upper_paths = []
    lower_paths = []
    
    for order_num in range(1, 15):
        fits_file = calibrated_dir / f"{output_base.stem}_order_{order_num:02d}.fits"
        if not fits_file.exists():
            logger.warning(f"⚠️  Пропуск среза {order_num}: файл не найден ({fits_file.name})")
            continue
        
        if order_num in upper_orders:
            upper_paths.append(fits_file)
        elif order_num in lower_orders:
            lower_paths.append(fits_file)
    
    logger.info(f"📦 Найдено файлов: верхняя группа - {len(upper_paths)}, нижняя группа - {len(lower_paths)}")
    
    if len(upper_paths) == 0 or len(lower_paths) == 0:
        logger.error("❌ Недостаточно срезов для построения двух векторов поляриметрии")
        return {}
    
    # 2. Загрузить спектры всех срезов для построения единой сетки
    all_paths = upper_paths + lower_paths
    all_spectra = [load_slice_spectrum(p) for p in all_paths]
    
    # 3. Вычислить единую сетку пересечения для ВСЕХ 14 срезов
    common_grid = compute_strict_common_grid(all_spectra)
    
    upper_spectra = [s for p, s in zip(all_paths, all_spectra) if p in upper_paths]
    lower_spectra = [s for p, s in zip(all_paths, all_spectra) if p in lower_paths]
    
    results = {}
    
    groups = [
        ('upper', upper_spectra, upper_orders, '_1.fits'),
        ('lower', lower_spectra, lower_orders, '_2.fits')
    ]
    
    for group_name, spec_list, order_list, suffix in groups:
        print(f"\n{'-' * 80}")
        print(f"Обработка {group_name.upper()} группы ({len(spec_list)} срезов) на единой сетке...")
        print(f"{'-' * 80}")
        
        try:
            result_vec = sum_group_to_grid(spec_list, common_grid, method=method)
            out_file = output_base.with_name(output_base.stem + suffix)
            save_polarimetry_vector(result_vec, out_file, order_list, group_name)
            
            results[group_name] = {
                'output_file': out_file,
                'orders_used': order_list,
                'wavelength_range': (result_vec['wavelengths'][0], result_vec['wavelengths'][-1]),
                'step': float(common_grid[1] - common_grid[0]),
                'total_points': len(result_vec['wavelengths'])
            }
            logger.info(f"✅ {group_name.capitalize()} группа сохранена: {out_file.name}")
        except Exception as e:
            logger.error(f"❌ Ошибка обработки группы {group_name}: {e}")
            import traceback
            traceback.print_exc()
    
    logger.info(f"\n{'=' * 60}")
    logger.info("📊 ИТОГИ СОЗДАНИЯ ВЕКТОРОВ ПОЛЯРИМЕТРИИ")
    logger.info('=' * 60)
    for group_name, res in results.items():
        logger.info(f"  {group_name.upper()}:")
        logger.info(f"    Файл: {res['output_file'].name}")
        logger.info(f"    Срезы: {res['orders_used']}")
        logger.info(f"    Точек: {res['total_points']}")
        logger.info(f"    Диапазон: {res['wavelength_range'][0]:.4f} - {res['wavelength_range'][1]:.4f} Å")
        logger.info(f"    Шаг: {res['step']:.6f} Å")
    
    if len(results) == 2:
        step_diff = abs(results['upper']['step'] - results['lower']['step'])
        logger.info(f"\n🎯 Проверка идентичности сеток векторов:")
        logger.info(f"    Разность начальных длин волн ΔCRVAL1: {abs(results['upper']['wavelength_range'][0] - results['lower']['wavelength_range'][0]):.2e} Å")
        logger.info(f"    Разность шагов ΔCDELT1: {step_diff:.2e} Å")
        logger.info(f"    Разность числа пикселей: {abs(results['upper']['total_points'] - results['lower']['total_points'])}")
    
    return results

def save_polarimetry_vector(spectrum_data, output_path, orders_used, group_name):
    """
    Сохраняет вектор поляриметрии в FITS с правильным WCS.
    
    Parameters:
    -----------
    spectrum_data : dict
        Данные спектра из sum_spectra_irregular
    output_path : Path
        Путь для сохранения
    orders_used : list
        Список использованных порядков
    group_name : str
        Имя группы ('upper' или 'lower')
    """
    try:
        # Primary HDU с потоком
        primary = fits.PrimaryHDU(spectrum_data['flux'])
        wl_step = spectrum_data['wavelengths'][1] - spectrum_data['wavelengths'][0]
    except Exception as e:
        logger.error(f"❌ ОТЛАДКА: Ошибка создания PrimaryHDU: {e}")
        return

# КОПИРУЕМ ВЕСЬ ИСХОДНЫЙ ЗАГОЛОВОК
    if 'header' in spectrum_data and spectrum_data['header'] is not None:
        # Копируем все карточки из исходного заголовка
        for card in spectrum_data['header'].cards:
            try:
                # Пропускаем системные ключи, которые будут перезаписаны
                if card.keyword not in ['SIMPLE', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'EXTEND', 
                                    'CTYPE1', 'CUNIT1', 'CRVAL1', 'CRPIX1', 'CDELT1', 'CD1_1']:
                    primary.header[card.keyword] = (card.value, card.comment)
            except (ValueError, KeyError, fits.verify.VerifyError):
                # Пропускаем проблемные карточки
                continue
    
    # WCS заголовок для линейной дисперсии
    primary.header['CTYPE1'] = 'WAVE'
    primary.header['CUNIT1'] = 'Angstrom'
    primary.header['CRVAL1'] = spectrum_data['wavelengths'][0]
    primary.header['CRPIX1'] = 1.0
    primary.header['CDELT1'] = wl_step
    primary.header['CD1_1'] = wl_step
    primary.header['NAXIS1'] = len(spectrum_data['flux'])
    
    # История обработки
    primary.header['HISTORY'] = 'Polarimetry vector created'
    primary.header['HISTORY'] = f'Summed {len(orders_used)} orders: {orders_used}'
    primary.header['HISTORY'] = f'Resampled to uniform grid with spectres'
    
    # Таблица с длинами волн и ошибками (для совместимости)
    try:
        col_wave = fits.Column(name='WAVELENGTH', format='D', unit='Angstrom',
                            array=spectrum_data['wavelengths'])
        col_flux = fits.Column(name='FLUX', format='D', unit='ADU',
                            array=spectrum_data['flux'])
        col_err = fits.Column(name='ERROR', format='D', unit='ADU',
                            array=spectrum_data['error'])
        
        table = fits.BinTableHDU.from_columns([col_wave, col_flux, col_err], 
                                            name='WAVELENGTH')
    except Exception as e:
        logger.error(f"❌ ОТЛАДКА: Ошибка создания таблицы: {e}")
        return
    
    # Сохраняем
    try:
        hdul = fits.HDUList([primary, table])
        hdul.writeto(output_path, overwrite=True)  

        logger.info(f"✓ Вектор сохранен: {output_path}")
        logger.info(f"✓ CDELT1: {wl_step:.6f} Å/пиксель")
    except Exception as e:
        logger.error(f"❌ ОТЛАДКА: Ошибка сохранения файла: {e}")
        return


def main():
    parser = argparse.ArgumentParser(
        description="Объединяет срезы в два вектора для поляриметрии"
    )
    parser.add_argument("calibrated_dir", 
                       help="Директория с откалиброванными срезами (order_*.fits)")
    parser.add_argument("output_base",
                       help="Базовое имя выходных файлов (будет добавлено _1.fits и _2.fits)")
    parser.add_argument("--upper-orders", default="1,2,3,4,5,6,7",
                       help="Номера верхних срезов через запятую (по умолчанию: 1,2,3,4,5,6,7)")
    parser.add_argument("--lower-orders", default="8,9,10,11,12,13,14",
                       help="Номера нижних срезов через запятую (по умолчанию: 8,9,10,11,12,13,14)")
    
    args = parser.parse_args()
    
    # Парсинг списков срезов
    upper = [int(x.strip()) for x in args.upper_orders.split(',')]
    lower = [int(x.strip()) for x in args.lower_orders.split(',')]
    
    # Выполнить объединение
    results = create_polarimetry_vectors(
        calibrated_dir=Path(args.calibrated_dir),
        output_base=args.output_base,
        upper_orders=upper,
        lower_orders=lower
    )
    
    if results:
        print(f"\n✅ Созданы два вектора:")
        print(f"   - {args.output_base}_1.fits (верхний луч)")
        print(f"   - {args.output_base}_2.fits (нижний луч)")


if __name__ == '__main__':
    main()
