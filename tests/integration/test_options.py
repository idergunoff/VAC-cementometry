"""Settings round trips with a partial TWF set and older files."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['MPLBACKEND'] = 'Agg'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtWidgets
from vac.app import create_window
from vac.io import legacy_options


class OptionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.window, self.controller = create_window()
        self.addCleanup(self.window.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'Настройки цементограммы.vac'
        exports = patch('vac.controller.exports.write_table')
        exports.start()
        self.addCleanup(exports.stop)

    def open_twf(self, name, controller=None):
        controller = self.controller if controller is None else controller
        path = ROOT / 'пример' / 'старое оборудование' / name
        with patch.object(QtWidgets.QFileDialog, 'getOpenFileName', return_value=(str(path), '')):
            controller.ui.Button_open_sig_old.click()

    def open_options(self, controller, path):
        with patch.object(QtWidgets.QFileDialog, 'getOpenFileName', return_value=(str(path), '')):
            controller.ui.pushButton_open_options.click()

    def test_partial_twf_curve_round_trip_with_and_without_open_measurements(self):
        self.open_twf('T_14_41.TWF')
        self.open_twf('T_14_40.TWF')
        ui = self.controller.ui
        with QtCore.QSignalBlocker(ui.checkBox_signal_old_1):
            ui.checkBox_signal_old_1.setChecked(False)
        ui.pushButton_cement_func.click()
        ui.pushButton_plus_func.click()
        ui.pushButton_fix_corr.click()
        ui.pushButton_plus_func.click()
        ui.doubleSpinBox_undefine_min.setValue(20)
        ui.doubleSpinBox_undefine_max.setValue(25)
        ui.pushButton_add_undefine.click()
        with QtCore.QSignalBlocker(ui.checkBox_abs_def):
            ui.checkBox_abs_def.setChecked(True)
        before = self.controller.state.interpretation
        with patch('vac.controller.choose_options_path', return_value=self.path), \
             patch('vac.controller.remember_options_path', return_value=True):
            ui.saveOptionsButton.click()

        fresh_window, fresh = create_window()
        self.addCleanup(fresh_window.close)
        self.open_options(fresh, self.path)
        after = fresh.state.interpretation
        self.assertIn('Настройки загружены', fresh.ui.label_info.text())
        self.assertTrue(fresh.state.old.signals.empty)
        self.assertEqual(fresh.ui.name_cement.text(), '2 T_14_40.TWF')
        pd.testing.assert_frame_equal(after.table, before.table)
        pd.testing.assert_frame_equal(after.automatic_table, before.automatic_table)
        self.assertEqual(after.intervals, before.intervals)
        self.assertEqual(after.frequency, before.frequency)
        self.assertTrue(fresh.ui.checkBox_abs_def.isChecked())
        for field in legacy_options.SETTING_FIELDS:
            self.assertEqual(getattr(fresh.ui, field).value(), getattr(ui, field).value())
        curve = fresh.ui.graphicsView.listDataItems()[0]
        np.testing.assert_array_equal(curve.xData, before.table.depth)
        np.testing.assert_array_equal(curve.yData, before.table.corr_sig)
        self.assertTrue(fresh.ui.editButton.isEnabled())
        self.assertTrue(fresh.ui.pushButton_save_cement.isEnabled())
        fresh.ui.sourceSignalButton.click()
        self.assertFalse(fresh.source_signal.amplitude.listDataItems())
        np.testing.assert_array_equal(fresh.source_signal.source.listDataItems()[0].yData,
                                      before.automatic_table.first_sig)
        fresh.ui.sourceSignalButton.click()

        # The saved channel was in slot 2. Open it in slot 1 and leave slot 2 selected.
        self.open_twf('T_14_40.TWF', fresh)
        self.open_twf('T_14_41.TWF', fresh)
        fresh.ui.checkBox_signal_old_1.setChecked(False)
        fresh.ui.checkBox_signal_old_2.setChecked(True)
        self.open_options(fresh, self.path)
        signals = fresh.state.old.signals
        rows = signals.depth.between(before.table.depth.min(), before.table.depth.max())
        fresh.ui.sourceSignalButton.click()
        amplitude = fresh.source_signal.amplitude.listDataItems()
        self.assertEqual(len(amplitude), 2)
        np.testing.assert_array_equal(amplitude[0].xData, signals.loc[rows, 'depth'])
        np.testing.assert_array_equal(amplitude[0].yData, signals.loc[rows, 1])
        pd.testing.assert_frame_equal(fresh.state.interpretation.table, before.table)

    def test_settings_do_not_use_a_different_twf_in_the_same_slot(self):
        self.open_twf('T_14_40.TWF')
        self.controller.ui.pushButton_int_cement.click()
        legacy_options.save(self.path, self.controller.capture_cement_options())

        fresh_window, fresh = create_window()
        self.addCleanup(fresh_window.close)
        self.open_twf('T_14_41.TWF', fresh)
        self.open_options(fresh, self.path)
        fresh.ui.sourceSignalButton.click()
        self.assertFalse(fresh.source_signal.amplitude.listDataItems())

    def test_old_settings_find_twf_by_name_even_if_channel_number_changed(self):
        self.open_twf('T_14_41.TWF')
        self.open_twf('T_14_40.TWF')
        legacy = ROOT / 'tests' / 'fixtures' / 'current' / 'old' / 'settings.vac'
        self.open_options(self.controller, legacy)
        result = self.controller.state.interpretation
        self.assertIn('Настройки загружены', self.controller.ui.label_info.text())
        self.assertEqual(result.signal.signal, '2 T_14_40.TWF')
        np.testing.assert_array_equal(result.table.corr_sig, legacy_options.load_trusted(legacy)['signal'])

        options = legacy_options.load_trusted(legacy)
        options['signal'].pop()
        legacy_options.save(self.path, options)
        self.open_options(self.controller, self.path)
        self.assertIn('Число точек', self.controller.ui.label_info.text())
        self.assertIs(self.controller.state.interpretation, result)

        self.path.write_bytes(b'')
        self.open_options(self.controller, self.path)
        self.assertIn('Не удалось загрузить', self.controller.ui.label_info.text())
        self.assertIs(self.controller.state.interpretation, result)
        self.open_options(self.controller, '')
        self.assertIs(self.controller.state.interpretation, result)

    def test_old_settings_restore_sum_from_partial_set(self):
        self.open_twf('T_14_41.TWF')
        self.open_twf('T_14_40.TWF')
        ui = self.controller.ui
        ui.pushButton_sum2_old.click()
        for checkbox, checked in ((ui.checkBox_signal_old_1, False), (ui.checkBox_signal_old_2, False),
                                  (ui.checkBox_sum2_old, True)):
            with QtCore.QSignalBlocker(checkbox):
                checkbox.setChecked(checked)
        ui.pushButton_int_cement.click()
        options = self.controller.capture_cement_options()
        options.pop('cementogram')
        self.assertEqual(options['name_signal'].strip(), '14 Old: 1 2')
        legacy_options.save(self.path, options)
        self.open_options(self.controller, self.path)
        self.assertIn('Настройки загружены', ui.label_info.text())
        np.testing.assert_array_equal(self.controller.state.interpretation.table.corr_sig, options['signal'])
        ui.sourceSignalButton.click()
        signals = self.controller.state.old.signals
        depth = self.controller.state.interpretation.table.depth
        rows = signals.depth.between(depth.min(), depth.max())
        amplitude = self.controller.source_signal.amplitude.listDataItems()
        self.assertEqual(len(amplitude), 2)
        np.testing.assert_array_equal(amplitude[0].yData, signals.loc[rows, 14])
