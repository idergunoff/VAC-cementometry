"""Compatibility with trusted legacy .vac pickle files.

Pickle can execute code. Only use load_trusted with files from a trusted source.
Keep the pickle protocol and the legacy fields for compatibility.
"""
from dataclasses import asdict
from pathlib import Path
import pickle
import tempfile

import numpy as np
import pandas as pd

from ..domain.models import Interpretation, QualityIntervals, SignalIdentity


SETTING_FIELDS = tuple('doubleSpinBox_' + name for name in (
    'int_min', 'int_max', 'min_cement', 'max_cement', 'defect1', 'defect2'))
CURVE_COLUMNS = ('depth', 'first_sig', 'func', 'corr_sig', 'corr_coeff')


def load_trusted(path):
    with open(path, 'rb') as stream:
        return pickle.load(stream)


def save(path, options):
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            # Python 3.14 defaults to protocol 5; legacy VAC files use protocol 4.
            pickle.dump(options, stream, protocol=4)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_settings(options):
    if not isinstance(options, dict) or not isinstance(options.get('name_signal'), str):
        raise ValueError('Ожидается файл настроек VAC.')
    values = {name: float(options[name]) for name in SETTING_FIELDS}
    start, end, _, _, first, second = values.values()
    if not np.isfinite(list(values.values())).all() or not 0 <= start <= end or first > second:
        raise ValueError('Некорректный интервал или уровни дефектов.')
    return values


def capture_curve(result, absolute_defects):
    table = result.table.drop(columns=['corr_sig', 'quality'], errors='ignore')
    return {
        'version': 1,
        'table': table.to_dict('list'),
        'automatic_table': (result.automatic_table.to_dict('list')
                            if result.automatic_table is not None else None),
        'equipment': result.signal.equipment if result.signal is not None else None,
        'source_name': result.signal.signal if result.signal is not None else '',
        'intervals': asdict(result.intervals),
        'damping': float(result.damping) if result.damping is not None else None,
        'frequency': result.frequency,
        'absolute_defects': absolute_defects,
    }


def restore_curve(options):
    saved = options['cementogram']
    if not isinstance(saved, dict) or saved.get('version') != 1:
        raise ValueError('Формат сохранённой цементограммы не поддерживается.')
    if not isinstance(saved['absolute_defects'], bool) or not isinstance(saved['interval_label'], str):
        raise ValueError('В файле указаны некорректные настройки дефектов.')
    table = pd.DataFrame(saved['table'] | {'corr_sig': options['signal']})
    table = table.loc[:, [*CURVE_COLUMNS, *(c for c in table if c not in CURVE_COLUMNS)]]
    if table.empty or not np.isfinite(table['depth'].to_numpy(dtype=float)).all():
        raise ValueError('В сохранённой цементограмме нет корректных глубин.')
    if not all(pd.api.types.is_numeric_dtype(table[column]) for column in CURVE_COLUMNS):
        raise ValueError('В сохранённой цементограмме есть некорректные значения.')
    automatic = pd.DataFrame(saved['automatic_table']) if saved['automatic_table'] is not None else None
    if automatic is not None and (not set(CURVE_COLUMNS) <= set(automatic) or
                                  not np.array_equal(automatic['depth'], table['depth'])):
        raise ValueError('Глубины исходной и отредактированной кривых различаются.')
    equipment = saved['equipment']
    # A revision number from a different session does not identify loaded measurements.
    identity = SignalIdentity(equipment, None, saved['source_name']) if equipment in ('new', 'old') else None
    return Interpretation(table=table, automatic_table=automatic, signal=identity,
                          frequency=saved['frequency'], damping=saved['damping'],
                          intervals=QualityIntervals(**saved['intervals']))
