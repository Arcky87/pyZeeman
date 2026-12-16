#!/usr/bin/env python3
"""
reduce4me.py - Полный пайплайн обработки спектров pyZeeman

Этапы обработки:
1. Препроцессинг (lister, trimmer, cosmic ray removal, bias/flat)
2. Трассировка порядков
3. Сопоставление ThAr с научными кадрами
4. Калибровка ThAr (интерактивная + автоматическая)
5. Экстракция и объединение в векторы поляриметрии

Автор: pyZeeman team
Версия: 2.0
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from astropy.io import fits
from typing import Optional

# Импорт модулей препроцессинга
from lister import lister
from trimmer import trimmer
from list_astroscrappy import list_cosmo_cleaner
from medianer import medianer
from list_subtractor import list_subtractor

# Импорт модулей трассировки
from not_so_simple_tracer import trace_orders

# Импорт модулей новой калибровки
from match_thar_to_science import match_thar_to_science
from thar_auto_calibration import (
    calibrate_first_thar_interactive,
    calibrate_all_slices_auto,
    load_calibration_solution,
    save_calibration_solution
)
from apply_calibration import apply_calibration_native, visualize_calibrated_spectra
from combine_orders import create_polarimetry_vectors

from measure_field import measure_magnetic_field_pair


# =============================================================================
# НАСТРОЙКА ЛОГИРОВАНИЯ
# =============================================================================

def setup_logging(data_dir: Path):
    """Настройка системы логирования"""
    log_file = data_dir / 'pyzeeman_pipeline.log'
    
    # Получаем root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Очищаем существующие handlers (на случай повторного вызова)
    logger.handlers.clear()
    
    # Формат сообщений
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    # FileHandler для записи в файл
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # StreamHandler для вывода в консоль
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger


def count_list_entries(list_file: Path) -> int:
    """Количество непустых строк в списке файлов (0, если списка нет)"""
    if not list_file.exists():
        return 0
    with open(list_file, 'r') as f:
        return sum(1 for line in f if line.strip())

def resolve_science_list(data_dir: Path, config: dict, logger) -> Path:
    """
    Определяет наиболее продвинутый существующий список научных кадров.
    Приоритет:
    1. temp/obj_CRR_bt_list.txt (после вычитания рассеянного света, если включено в конфиге)
    2. temp/obj_CRR_list.txt (после очистки космиков)
    3. temp/obj_list.txt (исходный после lister/trimmer)
    """
    temp_dir = data_dir / 'temp'
    scatter_enabled = config.get('preprocessing', {}).get('scatter_light', {}).get('enabled', False)

    candidates = []
    if scatter_enabled:
        candidates.append(temp_dir / 'obj_CRR_bt_list.txt')
    candidates.append(temp_dir / 'obj_CRR_list.txt')
    candidates.append(temp_dir / 'obj_list.txt')

    for cand in candidates:
        if cand.exists() and count_list_entries(cand) > 0:
            logger.info(f"Используется список научных кадров: {cand.name}")
            return cand

    # Если ни один не подошел, возвращаем целевой по конфигу (он вызовет понятную ошибку дальше)
    target = temp_dir / ('obj_CRR_bt_list.txt' if scatter_enabled else 'obj_CRR_list.txt')
    return target


def read_file_list(list_file: Path) -> list:
    """Читает список файлов, возвращает [Path]"""
    if not list_file.exists():
        return []
    with open(list_file, 'r', encoding='utf-8') as f:
        return [Path(line.strip()) for line in f if line.strip()]


# =============================================================================
# РАВНОПРАВНЫЕ ШАГИ ПРЕПРОЦЕССИНГА (Refinement-safe)
# =============================================================================

def run_lister(config, logger):
    """Шаг 1: Сортировка кадров по типам (bias, dark, flat, thar, obj)"""
    logger.info("=" * 80)
    logger.info("ШАГ: LISTER (Сортировка файлов)")
    logger.info("=" * 80)
    data_dir = Path(config['data_dir'])
    raw_dir = data_dir / 'RAW'
    temp_dir = data_dir / 'temp'
    raw_dir.mkdir(exist_ok=True)
    temp_dir.mkdir(exist_ok=True)

    files = lister(data_dir, raw_dir, temp_dir)
    if files is None:
        logger.error("❌ Ошибка сортировки файлов")
        return False
    logger.info("✓ Списки созданы в temp/")
    return True


def run_trimmer(config, logger):
    """Шаг 2: Обрезка overscan для всех найденных списков"""
    logger.info("=" * 80)
    logger.info("ШАГ: TRIMMER (Обрезка overscan)")
    logger.info("=" * 80)
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'

    area = config.get('preprocessing', {}).get('trim_area', [10, 615, 10, 4590])
    flip = config.get('preprocessing', {}).get('flip', False)

    trimmed_any = False
    for list_name in ['bias_list.txt', 'flat_list.txt', 'thar_list.txt', 'obj_list.txt']:
        list_file = temp_dir / list_name
        if list_file.exists() and count_list_entries(list_file) > 0:
            trimmer(data_dir, list_file, area, flip)
            logger.info(f"✓ {list_name} обрезан")
            trimmed_any = True

    if not trimmed_any:
        logger.warning("⚠️  Списки в temp/ не найдены. Сначала выполните шаг 'lister'.")
        return False
    return True


def run_cosmics(config, logger):
    """Шаг 3: Очистка космических частиц (Astroscrappy)"""
    logger.info("=" * 80)
    logger.info("ШАГ: COSMICS (Очистка космических частиц)")
    logger.info("=" * 80)
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'
    obj_list = temp_dir / 'obj_list.txt'

    if not obj_list.exists() or count_list_entries(obj_list) == 0:
        logger.error(f"❌ Список {obj_list} не найден или пуст! Сначала выполните шаг 'lister'.")
        return False

    cr_cfg = config.get('preprocessing', {}).get('cosmic_ray_params', {})
    status = list_cosmo_cleaner(
        dir_name=temp_dir,
        list_name='obj_list.txt',
        out_list_name='obj_CRR_list.txt',
        mask_list_name='obj_mask_list.txt',
        plot=False,
        rdn=config.get('ron', 5.6),
        gf=config.get('gain', 2.78),
        sigclip=cr_cfg.get('sigclip', 4.5),
        sigfrac=cr_cfg.get('sigfrac', 0.3),
        objlim=cr_cfg.get('objlim', 5.0),
        niter=cr_cfg.get('niter', 4)
    )
    logger.info(f"✓ Очистка космических частиц завершена ({status})")
    return True
def run_super_bias(config, logger):
    """Шаг 4: Создание мастер-кадра Super Bias"""
    logger.info("=" * 80)
    logger.info("ШАГ: SUPER-BIAS (Создание master bias)")
    logger.info("=" * 80)
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'
    bias_list = temp_dir / 'bias_list.txt'

    if not bias_list.exists() or count_list_entries(bias_list) == 0:
        logger.error(f"❌ Список {bias_list} не найден или пуст! Проверьте наличие bias-кадров.")
        return False

    s_bias_name = config.get('s_bias_name', 's_bias.fits')
    sbias_data = medianer(data_dir, bias_list, s_bias_name)
    logger.info(f"✓ Super bias создан: Mean={sbias_data[0]:.2f}, Median={sbias_data[1]:.2f}, Sigma={sbias_data[2]:.2f}")
    return True


def run_subtract_bias(config, logger):
    """Шаг 5: Вычитание Super Bias из flat, thar и научных кадров"""
    logger.info("=" * 80)
    logger.info("ШАГ: SUBTRACT-BIAS (Вычитание bias)")
    logger.info("=" * 80)
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'
    s_bias_name = config.get('s_bias_name', 's_bias.fits')
    s_bias_file = data_dir / s_bias_name

    if not s_bias_file.exists():
        logger.error(f"❌ Файл {s_bias_name} не найден! Сначала выполните шаг 'super-bias'.")
        return False

    obj_cand = temp_dir / 'obj_CRR_list.txt'
    if not obj_cand.exists() or count_list_entries(obj_cand) == 0:
        obj_cand = temp_dir / 'obj_list.txt'

    for list_file in [temp_dir / 'flat_list.txt', temp_dir / 'thar_list.txt', obj_cand]:
        if list_file.exists() and count_list_entries(list_file) > 0:
            status = list_subtractor(list_file, s_bias_file, 'Bias')
            logger.info(f"✓ {list_file.name}: {status}")
    return True


def run_scatter_light(config, logger):
    """Шаг 6: Удаление рассеянного света из научных кадров"""
    logger.info("=" * 80)
    logger.info("ШАГ: SCATTER-LIGHT (Удаление рассеянного света)")
    logger.info("=" * 80)
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'

    from backlong_zee import subtract_scattered_light
    border_width = config.get('preprocessing', {}).get('scatter_light', {}).get('border_width', 60)

    input_list = 'obj_CRR_list.txt'
    if not (temp_dir / input_list).exists() or count_list_entries(temp_dir / input_list) == 0:
        input_list = 'obj_list.txt'

    if not (temp_dir / input_list).exists() or count_list_entries(temp_dir / input_list) == 0:
        logger.error("❌ Не найден список научных кадров для удаления фона!")
        return False

    output_list = 'obj_CRR_bt_list.txt'
    status = subtract_scattered_light(
        dir_name=temp_dir,
        list_name=input_list,
        out_list_name=output_list,
        border_width=border_width,
        plot=False
    )
    logger.info(f"✓ Рассеянный свет удален ({status}), список: {output_list}")
    return True


def run_super_flat(config, logger):
    """Шаг 7: Создание мастер-кадра Super Flat (по flat или ThAr)"""
    logger.info("=" * 80)
    logger.info("ШАГ: SUPER-FLAT (Создание master flat)")
    logger.info("=" * 80)
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'
    s_flat_name = config.get('s_flat_name', 's_flat.fits')
    flat_list = temp_dir / 'flat_list.txt'
    thar_list = temp_dir / 'thar_list.txt'

    if count_list_entries(flat_list) > 0:
        source_list = flat_list
        source_type = 'FLAT'
    else:
        n_thars = count_list_entries(thar_list)
        if n_thars == 0:
            logger.error("❌ Нет ни flat, ни ThAr кадров: невозможно создать super flat")
            return False
        logger.warning(f"⚠️  Список {flat_list.name} пуст: {s_flat_name} будет построен по ThAr ({thar_list.name})")
        source_list = thar_list
        source_type = 'THAR'

    sflat_data = medianer(data_dir, source_list, s_flat_name)
    with fits.open(data_dir / s_flat_name, mode='update') as hdul:
        hdul[0].header['FLATSRC'] = (source_type, 'Frames used to build super flat')

    logger.info(f"✓ Super flat ({source_type}): Mean={sflat_data[0]:.2f}, Median={sflat_data[1]:.2f}, Sigma={sflat_data[2]:.2f}")
    return True


# =============================================================================
# ЭТАП 1: ПОЛНЫЙ ПРЕПРОЦЕССИНГ
# =============================================================================

def stage_1_preprocessing(config, logger):
    """
    Полный препроцессинг: последовательное выполнение шагов 1-7
    """
    logger.info("=" * 80)
    logger.info("ЭТАП 1: ПОЛНЫЙ ПРЕПРОЦЕССИНГ")
    logger.info("=" * 80)

    if not run_lister(config, logger):
        return False
    if not run_trimmer(config, logger):
        return False
    if config.get('preprocessing', {}).get('cosmic_ray_removal', True):
        if not run_cosmics(config, logger):
            return False
    if not run_super_bias(config, logger):
        return False
    if not run_subtract_bias(config, logger):
        return False
    if config.get('preprocessing', {}).get('scatter_light', {}).get('enabled', False):
        if not run_scatter_light(config, logger):
            return False
    if not run_super_flat(config, logger):
        return False

    logger.info("\n✓ Препроцессинг успешно завершён")
    return True


# =============================================================================
# ЭТАП 2: ТРАССИРОВКА
# =============================================================================

def stage_2_tracing(config, logger):
    """
    Трассировка спектральных порядков
    """
    logger.info("\n" + "="*80)
    logger.info("ЭТАП 2: ТРАССИРОВКА ПОРЯДКОВ")
    logger.info("="*80)
    
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'
    traced_dir = data_dir / 'TRACED_ORDERS'
    
    # Автоматическое определение актуального списка научных кадров
    obj_list = resolve_science_list(data_dir, config, logger)
    if not obj_list.exists() or count_list_entries(obj_list) == 0:
        logger.error(f"❌ Не найден список научных кадров ({obj_list})! Выполните препроцессинг.")
        return False
    
    # Параметры трассировки
    s_flat_name = config.get('s_flat_name', 's_flat.fits')
    flat_file = data_dir / s_flat_name
    
    if not flat_file.exists():
        logger.error(f"❌ Super flat не найден: {flat_file}! Сначала выполните шаг super-flat.")
        return False
    
    # Запуск пакетной трассировки
    logger.info(f"Flat файл: {flat_file}")
    logger.info(f"Список спектров: {obj_list}")
    logger.info(f"Выходная директория: {traced_dir}")
    
    try:
        trace_orders(
            flat_file=str(flat_file),
            spec_list=str(obj_list),
            output_dir=str(traced_dir),
            n_orders=config.get('n_orders', 14),
            n_points_for_fit=config.get('tracing', {}).get('n_points_for_fit', 10),
            smooth=config.get('tracing', {}).get('smooth', False),
            smooth_sigma=config.get('tracing', {}).get('smooth_sigma',1.0),
            flat_prominence=config.get('tracing', {}).get('flat_prominence', 50),
            getxwd_gauss=config.get('tracing', {}).get('getxwd_gauss', True),
            show_point_fits=config.get('tracing', {}).get('visualization', {}).get('show_point_fits', False),
            show_final_traces=config.get('tracing', {}).get('visualization', {}).get('show_final_traces', False),
            save_plots=config.get('tracing', {}).get('visualization', {}).get('save_plots', False),
            overwrite=config.get('tracing', {}).get('overwrite', False),
            save_format=config.get('tracing', {}).get('save_format', json)
        )
        logger.info("✓ Трассировка завершена")
        return True
    except Exception as e:
        logger.error(f"! Ошибка трассировки: {e}")
        import traceback
        traceback.print_exc()
        return False


# =============================================================================
# ЭТАП 3: СОПОСТАВЛЕНИЕ THAR
# =============================================================================

def stage_3_match_thar(config, logger):
    """
    Сопоставление ThAr с научными кадрами
    """
    logger.info("\n" + "="*80)
    logger.info("ЭТАП 3: СОПОСТАВЛЕНИЕ THAR")
    logger.info("="*80)
    
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'
    
    # Получить пути к спискам
    obj_list_file = resolve_science_list(data_dir, config, logger)
    thar_list_file = temp_dir / 'thar_list.txt'
    
    if not obj_list_file.exists() or not thar_list_file.exists():
        logger.error(f"❌ Не найдены списки файлов ({obj_list_file.name} или {thar_list_file.name})")
        return False
    
    # Прочитать списки и создать List[Path]
    logger.info("Загрузка списков файлов...")
    with open(obj_list_file, 'r') as f:
        obj_files = [Path(line.strip()) for line in f if line.strip()]
    
    with open(thar_list_file, 'r') as f:
        thar_files = [Path(line.strip()) for line in f if line.strip()]
    
    logger.info(f"Загружено: {len(obj_files)} объектных, {len(thar_files)} ThAr")
    
    # Запустить сопоставление (передаём списки Path объектов)
    logger.info("Запуск match_thar_to_science...")
    try:
        match_thar_to_science(obj_files, thar_files)
        logger.info("✓ THAR_REF добавлены в заголовки")
    except Exception as e:
        logger.error(f"! Ошибка сопоставления: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


# =============================================================================
# ЭТАП 4: КАЛИБРОВКА THAR
# =============================================================================

def stage_4_thar_calibration(config, logger):
    """
    Калибровка ThAr: интерактивная (первый раз) + автоматическая (остальные)
    """
    logger.info("\n" + "="*80)
    logger.info("ЭТАП 4: КАЛИБРОВКА THAR")
    logger.info("="*80)
    
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'
    traced_dir = data_dir / 'TRACED_ORDERS'
    calib_dir = data_dir / 'CALIBRATIONS'
    calib_dir.mkdir(exist_ok=True)
    
    reference_file = calib_dir / 'reference_solution.json'
    reference_order = config.get('reference_order', 11)
    atlas_file = Path(config.get('atlas_file', 'thar.dat'))
    
    # Получить список научных кадров
    obj_list = resolve_science_list(data_dir, config, logger)
    if not obj_list.exists() or count_list_entries(obj_list) == 0:
        logger.error(f"❌ Не найден список научных кадров ({obj_list})! Выполните препроцессинг.")
        return False
    
    with open(obj_list, 'r') as f:
        science_files = [Path(line.strip()) for line in f if line.strip()]
    
    logger.info(f"Загружено научных кадров: {len(science_files)}")

    # Параметры калибровки из конфига
    calib_config = config.get('calibration', {})
    
    peak_params = calib_config.get('peak_detection', {
        'prominence_sigma': 15.0,
        'width_range': (1.8, 3.5),
        'distance_pixels': 10
    })
    
    matching_params = calib_config.get('matching', {
        'wavelength_tolerance': 0.5,
        'max_shift_pixels': 3.0
    })
    
    quality_params = calib_config.get('quality_thresholds', {
        'rms_excellent': 0.03,
        'rms_good': 0.09,
        'rms_warning': 0.25
    })
    
    viz_params = calib_config.get('visualization', {
        'save_plots': False,
        'output_format': 'png',
        'dpi': 150
    })
    
    # 4.1 Проверка наличия reference решения
    if not reference_file.exists():
        logger.info("\n4.1 Reference решение не найдено. Требуется интерактивная калибровка.")
        logger.info("="*80)
        logger.info("ИНТЕРАКТИВНАЯ КАЛИБРОВКА (первый раз за ночь)")
        logger.info("="*80)
        
        # Взять первый кадр для примера
        first_science = science_files[0]
        
        # Прочитать THAR_REF
        with fits.open(first_science) as hdul:
            thar_ref = hdul[0].header.get('THAR_REF', None)
        
        if not thar_ref:
            logger.error("! THAR_REF не найден в заголовке первого кадра")
            return False
        
        thar_file = data_dir / thar_ref
        trace_file = traced_dir / f"{first_science.stem}_traced.json"
        
        logger.info(f"ThAr файл: {thar_file.name}")
        logger.info(f"Trace файл: {trace_file.name}")
        logger.info(f"Опорный срез: {reference_order}")
        logger.info("\nЗапуск интерактивной калибровки...")
        logger.info("Следуйте инструкциям в графическом окне!")
        
        # Параметры поиска линий для интерактивной калибровки
        interactive_peak_params = config.get('calibration', {}).get('interactive_peak_detection', {
            'prominence_sigma': 5.0,
            'width_range': (1.0, 7.5),
            'distance_pixels': 10
        })

        # Интерактивная калибровка
        try:
            reference_solution = calibrate_first_thar_interactive(
                thar_file=thar_file,
                trace_file=trace_file,
                order_num=reference_order,
                atlas_file=atlas_file,
                gain=config.get('gain', 2.78),
                ron_e=config.get('ron', 5.6),
                poly_degree=config.get('poly_degree', 5),
                peak_params=interactive_peak_params
            )
            
            if reference_solution:
                save_calibration_solution(reference_solution, reference_file)
                logger.info(f"\n✓ Reference решение сохранено: {reference_file}")
            else:
                logger.error("! Интерактивная калибровка не завершена")
                return False
        except Exception as e:
            logger.error(f"! Ошибка интерактивной калибровки: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        logger.info(f"✓ Reference решение найдено: {reference_file}")
    
    # Загрузить reference
    reference_solution = load_calibration_solution(reference_file)
    if not reference_solution:
        logger.error("! Не удалось загрузить reference")
        return False
    
    # 4.2 Автоматическая калибровка для каждого кадра
    logger.info("\n4.2 Автоматическая калибровка всех кадров...")
    logger.info("="*60)
    
    for science_file in science_files:
        logger.info(f"\nКадр: {science_file.name}")
        
        # Прочитать THAR_REF
        with fits.open(science_file) as hdul:
            thar_ref = hdul[0].header.get('THAR_REF', None)
        
        if not thar_ref:
            logger.warning(f"! THAR_REF не найден в {science_file.name}, пропуск")
            continue
        
        thar_file = data_dir / thar_ref
        trace_file = traced_dir / f"{science_file.stem}_traced.json"
        calib_output = calib_dir / f"{science_file.stem}_FULL.json"
        
        if not trace_file.exists():
            logger.warning(f"! Trace не найден: {trace_file.name}, пропуск")
            continue
        
        logger.info(f"  THAR_REF: {thar_ref}")
        logger.info(f"  Trace: {trace_file.name}")
        
        # Создать FULL калибровку
        try:
            full_calibration = calibrate_all_slices_auto(
                thar_file=thar_file,
                trace_file=trace_file,
                reference_order=reference_order,
                reference_solution=reference_solution,
                atlas_file=atlas_file,
                poly_degree=config.get('poly_degree', 4),
                rms_excellent=quality_params['rms_excellent'],
                rms_good=quality_params['rms_good'],
                rms_warning=quality_params['rms_warning'],
                pixel_tolerance=matching_params.get('max_shift_pixels', 3.0),
                wavelength_tolerance=matching_params.get('wavelength_tolerance', 0.5),
                peak_params=peak_params,
                compare_template=False
            )
            
            if full_calibration:
                save_calibration_solution(full_calibration, calib_output)
                logger.info(f"  ✓ Калибровка: {calib_output.name}")
                
                # Визуализация если включена
                if viz_params['save_plots']:
                    from thar_auto_calibration import visualize_all_slices_calibration
                    viz_file = calib_dir / f"{science_file.stem}_calibration.{viz_params['output_format']}"
                    visualize_all_slices_calibration(full_calibration, viz_file)
            else:
                logger.warning(f"  ! Калибровка не удалась для {science_file.name}")
        except Exception as e:
            logger.error(f"  ! Ошибка: {e}")
    
    logger.info("\n✓ Калибровка ThAr завершена")
    
    # # Создать сводную визуализацию всех ThAr
    # logger.info("\nСоздание сводной визуализации опорных срезов...")
    # from thar_auto_calibration import visualize_reference_order_all_thars
        
    # viz_all_thars = calib_dir / "all_thars_reference_order.pdf"
    # visualize_reference_order_all_thars(
    #     calib_dir=calib_dir,
    #     reference_file=reference_file,
    #     output_file=viz_all_thars,
    #     data_dir=data_dir
    # )
    
    return True


# =============================================================================
# ЭТАП 5: ЭКСТРАКЦИЯ И ОБЪЕДИНЕНИЕ
# =============================================================================

def stage_5_extraction(config, logger):
    """
    Экстракция спектров и объединение в векторы поляриметрии
    """
    logger.info("\n" + "="*80)
    logger.info("ЭТАП 5: ЭКСТРАКЦИЯ И ОБЪЕДИНЕНИЕ")
    logger.info("="*80)
    
    data_dir = Path(config['data_dir'])
    temp_dir = data_dir / 'temp'
    traced_dir = data_dir / 'TRACED_ORDERS'
    calib_dir = data_dir / 'CALIBRATIONS'
    calibrated_dir = data_dir / 'CALIBRATED'
    final_dir = data_dir / 'FINAL'
    
    calibrated_dir.mkdir(exist_ok=True)
    final_dir.mkdir(exist_ok=True)
    
    # Получить список научных кадров
    obj_list = resolve_science_list(data_dir, config, logger)
    if not obj_list.exists() or count_list_entries(obj_list) == 0:
        logger.error(f"❌ Не найден список научных кадров ({obj_list})! Выполните препроцессинг.")
        return False
    
    with open(obj_list, 'r') as f:
        science_files = [Path(line.strip()) for line in f if line.strip()]
    
    logger.info(f"Научных кадров для экстракции: {len(science_files)}")
    
    upper_orders = config.get('upper_orders', [1,2,3,4,5,6,7])
    lower_orders = config.get('lower_orders', [8,9,10,11,12,13,14])
    
    # Обработать каждый кадр
    for science_file in science_files:
        logger.info(f"\n{'='*60}")
        logger.info(f"Кадр: {science_file.name}")
        logger.info("="*60)
        
        trace_file = traced_dir / f"{science_file.stem}_traced.json"
        calib_file = calib_dir / f"{science_file.stem}_FULL.json"
        output_dir = calibrated_dir / science_file.stem
        
        if not trace_file.exists():
            logger.warning(f"! Trace не найден, пропуск")
            continue
        
        if not calib_file.exists():
            logger.warning(f"! Калибровка не найдена, пропуск")
            continue
        
        # 5.1 Применение калибровки
        logger.info("5.1 Применение калибровки...")
        try:
            results = apply_calibration_native(
                science_file=science_file,
                trace_file=trace_file,
                calibration_file=calib_file,
                output_dir=output_dir,
                gain=config.get('gain', 2.78),
                ron_e=config.get('ron', 5.6)
            )
            
            if results:
                logger.info(f"✓ Извлечено {len(results)} срезов")
                sci_name = Path(science_file).stem
                visualize_calibrated_spectra(calibrated_data=results,
                                             output_file=Path(science_file.parent/"CALIBRATED"/f"calib_orders_{sci_name}.pdf"),
                                             title=f'Откалиброванный спектр: {sci_name}')
            else:
                logger.warning("! Экстракция не удалась")
                continue
        except Exception as e:
            logger.error(f"! Ошибка экстракции: {e}")
            continue
        
        # 5.2 Объединение в векторы
        logger.info("\n5.2 Объединение в векторы...")
        try:
            output_base = final_dir / science_file.stem
            
            vectors = create_polarimetry_vectors(
                calibrated_dir=output_dir,
                output_base=output_base,
                upper_orders=upper_orders,
                lower_orders=lower_orders
            )
            
            if vectors:
                logger.info(f"✓ Векторы созданы:")
                logger.info(f"  {output_base}_1.fits")
                logger.info(f"  {output_base}_2.fits")
            else:
                logger.warning("! Объединение не удалось")
                continue
        except Exception as e:
            logger.error(f"! Ошибка объединения: {e}")
            continue
        
        # 5.3 Барицентрическая коррекция финальных векторов
        if config.get('barycentric_correction', {}).get('enabled', True):
            logger.info(f"\n5.3 Барицентрическая коррекция для...")
            
            try:
                from barycorr import process_vector_files, OBSERVATORY
                
                # Получить координаты обсерватории из конфига
                obs_config = config.get('observatory', OBSERVATORY)
                
                # Применить коррекцию к финальным векторам в директории FINAL
                success = process_vector_files(
                    final_dir=final_dir,
                    science_file=science_file,
                    observatory=obs_config
                )
                
                if success:
                    logger.info("  ✓ Барицентрическая коррекция применена к финальным векторам")
                else:
                    logger.warning("  ! Барицентрическая коррекция не удалась")
            except Exception as e:
                logger.error(f"  ! Ошибка барицентрической коррекции: {e}")
                import traceback
                traceback.print_exc()
        else:
            logger.info("\n5.3 Барицентрическая коррекция отключена в конфигурации")
    
    logger.info("\n✓ Экстракция и объединение завершены")
    return True
def run_barycorr(config, logger):
    """
    Шаг 12: Барицентрическая коррекция уже объединенных векторов в директории FINAL
    """
    logger.info("=" * 80)
    logger.info("ШАГ: BARYCORR (Барицентрическая коррекция векторов)")
    logger.info("=" * 80)
    data_dir = Path(config['data_dir'])
    final_dir = data_dir / 'FINAL'

    if not config.get('barycentric_correction', {}).get('enabled', True):
        logger.info("Барицентрическая коррекция отключена в конфигурации (enabled=false)")
        return True

    from barycorr import process_vector_files, OBSERVATORY
    obs_config = config.get('observatory', OBSERVATORY)

    obj_list = resolve_science_list(data_dir, config, logger)
    science_files = read_file_list(obj_list)
    if not science_files:
        logger.error("❌ Не найден список научных кадров для сопоставления заголовков!")
        return False

    success_total = 0
    for sci in science_files:
        try:
            if process_vector_files(final_dir=final_dir, science_file=sci, observatory=obs_config):
                success_total += 1
        except Exception as e:
            logger.error(f"❌ Ошибка барицентрической коррекции для {sci.name}: {e}")

    logger.info(f"✓ Барицентрическая коррекция завершена ({success_total}/{len(science_files)} кадров)")
    return True


def stage_6_measure_magnetic_field(config, logger, interactive=False):
    """
    Этап 6: Измерение продольного магнитного поля звезд <Bz>.
    Группирует файлы *_barycorr_*.fits в FINAL по объектам и парам экспозиций,
    вычисляет Bz, Bz_null и строит диагностические графики.
    """
    logger.info("=" * 80)
    logger.info("ЭТАП 6: ИЗМЕРЕНИЕ МАГНИТНОГО ПОЛЯ ЗВЕЗД <Bz>")
    logger.info("=" * 80)

    data_dir = Path(config['data_dir'])
    final_dir = data_dir / "FINAL"
    results_dir = data_dir / "Bz_RESULTS"
    results_dir.mkdir(parents=True, exist_ok=True)

    mag_cfg = config.get('magnetic_field', {}).copy()
    if interactive:
        mag_cfg['interactive'] = True

    # 1. Поиск всех пар векторов _barycorr_1.fits и _barycorr_2.fits
    files_1 = sorted(final_dir.glob("*_barycorr_1.fits"))
    if not files_1:
        logger.warning(f"Не найдены файлы *_barycorr_1.fits в {final_dir}")
        return False

    # 2. Группировка экспозиций по имени объекта
    objects_frames = {}
    for f1 in files_1:
        f2 = f1.parent / f1.name.replace('_barycorr_1.fits', '_barycorr_2.fits')
        if not f2.exists():
            logger.warning(f"Для файла {f1.name} не найден парный луч 2 ({f2.name}), пропуск")
            continue

        try:
            with fits.open(f1) as hdul:
                obj_name = hdul[0].header.get('OBJECT', 'Unknown').strip()
                time_obs = hdul[0].header.get('TIME-OBS', '')
                date_obs = hdul[0].header.get('DATE-OBS', '')
        except Exception as e:
            logger.error(f"Ошибка чтения заголовка {f1.name}: {e}")
            obj_name = 'Unknown'
            time_obs, date_obs = '', ''

        objects_frames.setdefault(obj_name, []).append({
            'f1': f1,
            'f2': f2,
            'time': f"{date_obs}T{time_obs}"
        })

    logger.info(f"Найдено объектов для измерения магнитного поля: {len(objects_frames)}")
    all_summaries = []

    # 3. Обработка пар экспозиций для каждого объекта
    for obj_name, frames in sorted(objects_frames.items()):
        # Сортируем экспозиции по времени наблюдения
        frames.sort(key=lambda x: x['time'])
        n_frames = len(frames)
        logger.info(f"\nОбъект '{obj_name}': доступно {n_frames} экспозиций")

        if n_frames < 2:
            logger.warning(f"  ⚠️ Для объекта '{obj_name}' только {n_frames} экспозиция (требуется пара с поворотом пластинки), пропуск")
            continue

        # Обрабатываем парами: (0, 1), (2, 3) и т.д.
        for pair_idx in range(0, n_frames - 1, 2):
            fr1 = frames[pair_idx]
            fr2 = frames[pair_idx + 1]

            pair_label = f"{obj_name}_pair{pair_idx // 2 + 1}"
            logger.info(f"  Запуск измерения для пары {pair_idx // 2 + 1}: {fr1['f1'].stem} + {fr2['f1'].stem}")

            try:
                summary = measure_magnetic_field_pair(
                    frame1_files=[fr1['f1'], fr1['f2']],
                    frame2_files=[fr2['f1'], fr2['f2']],
                    output_dir=results_dir,
                    object_name=pair_label,
                    config=mag_cfg,
                )
                all_summaries.append(summary)
            except Exception as e:
                logger.error(f"  ❌ Ошибка измерения поля для {pair_label}: {e}")
                import traceback
                traceback.print_exc()

    # 4. Итоговая сводка
    logger.info("\n" + "=" * 80)
    logger.info("ИТОГОВАЯ СВОДКА ИЗМЕРЕНИЙ МАГНИТНОГО ПОЛЯ:")
    logger.info("=" * 80)
    for s in all_summaries:
        status_null = "OK" if s['null_ok'] else "WARNING (>3σ)"
        logger.info(
            f"  {s['object']:20s}: Bz = {s['bz_gauss']:+7.1f} ± {s['sigma_ext']:5.1f} G | "
            f"Bz_null = {s['bz_null']:+7.1f} ± {s['sigma_null']:5.1f} G [{status_null}] | "
            f"χ²_red = {s['chi2_red']:.2f}"
        )

    # Сохраняем сводный JSON
    summary_file = results_dir / "all_Bz_summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)
    logger.info(f"\n✓ Сводная таблица сохранена: {summary_file}")

    return True




# Реестр равноправных шагов пайплайна
PIPELINE_STEPS = [
    {
        'name': 'lister',
        'aliases': ['sort', 'list'],
        'description': '1. Сортировка кадров по типам (bias, flat, thar, obj)',
        'func': run_lister
    },
    {
        'name': 'trimmer',
        'aliases': ['trim'],
        'description': '2. Обрезка overscan',
        'func': run_trimmer
    },
    {
        'name': 'cosmics',
        'aliases': ['crr', 'cosmo'],
        'description': '3. Очистка космических частиц',
        'func': run_cosmics
    },
    {
        'name': 'super-bias',
        'aliases': ['bias', 'sbias'],
        'description': '4. Создание мастер-кадра Super Bias',
        'func': run_super_bias
    },
    {
        'name': 'subtract-bias',
        'aliases': ['sub-bias', 'subbias'],
        'description': '5. Вычитание Super Bias из flat, thar и научных кадров',
        'func': run_subtract_bias
    },
    {
        'name': 'scatter-light',
        'aliases': ['scatter', 'background'],
        'description': '6. Удаление рассеянного света',
        'func': run_scatter_light
    },
    {
        'name': 'super-flat',
        'aliases': ['flat', 'sflat'],
        'description': '7. Создание мастер-кадра Super Flat (по flat или ThAr)',
        'func': run_super_flat
    },
    {
        'name': 'preprocessing',
        'aliases': ['prep', 'stage1'],
        'description': '1-7. Полный препроцессинг (lister..super-flat)',
        'func': stage_1_preprocessing
    },
    {
        'name': 'tracing',
        'aliases': ['trace', 'stage2'],
        'description': '8. Трассировка спектральных порядков',
        'func': stage_2_tracing
    },
    {
        'name': 'match-thar',
        'aliases': ['match', 'stage3'],
        'description': '9. Сопоставление ThAr с научными кадрами',
        'func': stage_3_match_thar
    },
    {
        'name': 'calibration',
        'aliases': ['calib', 'thar', 'stage4'],
        'description': '10. Калибровка длин волн ThAr',
        'func': stage_4_thar_calibration
    },
    {
        'name': 'extraction',
        'aliases': ['extract', 'combine', 'stage5'],
        'description': '11. Экстракция 14 срезов и сведение в лучи 1 и 2',
        'func': stage_5_extraction
    },
    {
        'name': 'barycorr',
        'aliases': ['bary'],
        'description': '12. Барицентрическая коррекция финальных векторов',
        'func': run_barycorr
    },
    {
        'name': 'field',
        'aliases': ['bz', 'mag', 'magnetic', 'stage6'],
        'description': '13. Измерение продольного магнитного поля звезд <Bz>',
        'func': lambda cfg, log: stage_6_measure_magnetic_field(
            cfg, log, interactive=cfg.get('_cmd_interactive', False)
        )
    },
]

# Каноническая последовательность полного пайплайна (без составного 'preprocessing')
DEFAULT_EXECUTION_SEQUENCE = [
    'lister', 'trimmer', 'super-bias', 'subtract-bias', 'cosmics', 
    'scatter-light', 'super-flat', 'tracing', 'match-thar',
    'calibration', 'extraction', 'barycorr', 'field'
]


def resolve_step_name(name_or_alias: str) -> Optional[str]:
    """Находит каноническое имя шага по имени или алиасу"""
    target = name_or_alias.strip().lower().replace('_', '-')
    for s in PIPELINE_STEPS:
        if s['name'] == target or target in s['aliases']:
            return s['name']
    return None


def get_step_by_name(name: str) -> Optional[dict]:
    """Возвращает словарь шага по его каноническому имени"""
    for s in PIPELINE_STEPS:
        if s['name'] == name:
            return s
    return None

def print_pipeline_steps():
    """Выводит список всех доступных шагов с описаниями"""
    print("\n" + "=" * 80)
    print("ДОСТУПНЫЕ ШАГИ ПАЙПЛАЙНА pyZeeman (--step <name>):")
    print("=" * 80)
    for s in PIPELINE_STEPS:
        aliases_str = f" [алиасы: {', '.join(s['aliases'])}]" if s['aliases'] else ""
        print(f"  • {s['name']:15s}: {s['description']}{aliases_str}")
    print("=" * 80)
    print("Примеры запуска:")
    print("  python3 reduce4me.py config.json --step cosmics")
    print("  python3 reduce4me.py config.json --step tracing")
    print("  python3 reduce4me.py config.json --from calibration --to field")
    print("  python3 reduce4me.py config.json --step field --interactive\n")


# =============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="pyZeeman Pipeline - Полная и пошаговая обработка спектров",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('config', nargs='?', default=None, help='Файл конфигурации (JSON)')

    # Автономный выбор шагов
    parser.add_argument('--step', default=None,
                        help='Выполнить только указанный шаг (например: cosmics, tracing, calibration, field)')
    parser.add_argument('--from-step', dest='from_step', default=None,
                        help='Начать выполнение с указанного шага')
    parser.add_argument('--to-step', dest='to_step', default=None,
                        help='Закончить выполнение на указанном шаге (включительно)')
    parser.add_argument('--list-steps', action='store_true',
                        help='Показать список всех доступных шагов и завершить работу')

    # Опции измерения поля и совместимости
    parser.add_argument('--interactive', action='store_true',
                        help='Интерактивный режим контроля континуума при измерении поля')

    # Флаги обратной совместимости (legacy flags)
    parser.add_argument('--skip-preprocessing', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--skip-tracing', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--skip-matching', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--skip-calibration', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--skip-extraction', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--only-calibration', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--only-extraction', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--skip-field', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--only-field', action='store_true', help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.list_steps:
        print_pipeline_steps()
        return 0

    if not args.config:
        parser.print_help()
        print("\nОшибка: не указан файл конфигурации (JSON).")
        return 1

    # Загрузить конфигурацию
    with open(args.config, 'r', encoding='utf-8') as f:
        config = json.load(f)

    if args.interactive:
        config['_cmd_interactive'] = True

    data_dir = Path(config['data_dir'])
    logger = setup_logging(data_dir)

    start_time = datetime.now()

    # Определение списка шагов для выполнения
    steps_to_run = []

    if args.step:
        c_name = resolve_step_name(args.step)
        if not c_name:
            logger.error(f"❌ Неизвестный шаг: '{args.step}'. Запустите с --list-steps для просмотра.")
            return 1
        steps_to_run = [c_name]

    elif args.from_step or args.to_step:
        start_step = resolve_step_name(args.from_step) if args.from_step else DEFAULT_EXECUTION_SEQUENCE[0]
        end_step = resolve_step_name(args.to_step) if args.to_step else DEFAULT_EXECUTION_SEQUENCE[-1]

        if not start_step:
            logger.error(f"❌ Неизвестный шаг --from-step: '{args.from_step}'")
            return 1
        if not end_step:
            logger.error(f"❌ Неизвестный шаг --to-step: '{args.to_step}'")
            return 1

        seq = DEFAULT_EXECUTION_SEQUENCE
        if start_step not in seq or end_step not in seq:
            logger.error("❌ Шаги диапазона должны быть из канонической последовательности.")
            return 1

        idx1 = seq.index(start_step)
        idx2 = seq.index(end_step)
        if idx1 > idx2:
            logger.error(f"❌ Начальный шаг '{start_step}' идет позже конечного '{end_step}'!")
            return 1
        steps_to_run = seq[idx1:idx2 + 1]

    elif args.only_field:
        steps_to_run = ['field']
    elif args.only_extraction:
        steps_to_run = ['extraction', 'barycorr']
    elif args.only_calibration:
        steps_to_run = ['calibration']
    else:
        seq = list(DEFAULT_EXECUTION_SEQUENCE)
        if args.skip_preprocessing:
            for s in ['lister', 'trimmer', 'cosmics', 'super-bias', 'subtract-bias', 'scatter-light', 'super-flat']:
                if s in seq: seq.remove(s)
        if args.skip_tracing and 'tracing' in seq:
            seq.remove('tracing')
        if args.skip_matching and 'match-thar' in seq:
            seq.remove('match-thar')
        if args.skip_calibration and 'calibration' in seq:
            seq.remove('calibration')
        if args.skip_extraction:
            if 'extraction' in seq: seq.remove('extraction')
            if 'barycorr' in seq: seq.remove('barycorr')
        if args.skip_field and 'field' in seq:
            seq.remove('field')
        steps_to_run = seq
    
    logger.info("=" * 80)
    logger.info("pyZeeman Pipeline - Автономная обработка спектров")
    logger.info("=" * 80)
    logger.info(f"Время старта: {start_time}")
    logger.info(f"Директория данных: {data_dir}")
    logger.info(f"Конфигурация: {args.config}")
    logger.info(f"Запланированные шаги ({len(steps_to_run)}): {', '.join(steps_to_run)}")
    logger.info("=" * 80)

    try:
        for idx, step_name in enumerate(steps_to_run, 1):
            step_info = get_step_by_name(step_name)
            if not step_info:
                logger.error(f"❌ Ошибка реестра: не найден шаг '{step_name}'")
                return 1

            logger.info(f"\n[{idx}/{len(steps_to_run)}] Запуск шага '{step_name}'...")
            success = step_info['func'](config, logger)
            if not success:
                logger.error(f"\n❌ Шаг '{step_name}' завершился с ошибкой! Остановка пайплайна.")
                return 1

        end_time = datetime.now()
        duration = end_time - start_time

        logger.info("\n" + "=" * 80)
        logger.info("ОБРАБОТКА УСПЕШНО ЗАВЕРШЕНА!")
        logger.info("=" * 80)
        logger.info(f"Выполненные шаги: {', '.join(steps_to_run)}")
        logger.info(f"Время окончания: {end_time}")
        logger.info(f"Длительность: {duration}")
        logger.info("=" * 80)
        return 0

    except Exception as e:
        logger.error(f"\n❌ КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
