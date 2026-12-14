from pathlib import Path
import numpy as np
from astropy.io import fits

from extract_order_spectrum import extract_order_summed, load_trace_data
from thar_auto_calibration import load_calibration_solution
from apply_calibration import save_spectrum_native

def extract_thar_self_calibrated(
    thar_file: Path,
    trace_file: Path,
    calibration_file: Path,
    output_dir: Path,
    orders=None,
    gain: float = 2.78,
    ron_e: float = 5.6,
) -> dict | None:
    """
    Экстракция ThAr-спектра по срезам с применением калибровки,
    полученной по ЭТОМУ ЖЕ кадру.

    Сохраняет по одному FITS на срез в формате apply_calibration_native
    (Primary + WAVELENGTH table).
    """
    with fits.open(thar_file) as hdul:
        thar_data = np.maximum(hdul[0].data, 1e-6)
        header = hdul[0].header

    trace = load_trace_data(trace_file)
    calib = load_calibration_solution(calibration_file)
    if trace is None or calib is None:
        return None

    # диагностика: точно ли калибровка из этого ThAr?
    calib_thar = calib.get('thar_file', '?')
    if calib_thar != thar_file.name:
        print(f"⚠ калибровка построена по {calib_thar}, "
              f"а применяем к {thar_file.name}")

    slices = calib['slices']
    if orders is None:
        orders = sorted(int(k) for k in slices.keys())

    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for order in orders:
        key = str(order)
        if key not in slices:
            print(f"срез {order}: нет в калибровке, пропуск")
            continue

        x, flux = extract_order_summed(thar_data, trace, order)
        if x is None:
            print(f"срез {order}: экстракция не удалась")
            continue

        model = np.poly1d(slices[key]['model'])
        wl = model(x)
        err = np.sqrt(np.maximum(flux, 1e-6) * gain + ron_e ** 2) / gain

        results[order] = {
            'wavelength': wl,
            'flux': flux,
            'error': err,
            'model_coeffs': slices[key]['model'],
            'rms': slices[key].get('rms_angstrom', 0.0),
        }

        save_spectrum_native(
            results[order],
            output_dir / f"{thar_file.stem}_order_{order:02d}.fits",
            header,
        )
        print(f"срез {order}: {len(wl)} точек, "
              f"λ={wl[0]:.1f}…{wl[-1]:.1f} Å")

    return results