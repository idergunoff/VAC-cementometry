"""Read-only source view; the editor and its plot remain intact in the stack."""
import numpy as np
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg

from ..processing.interpretation import matches_channel_name


class SourceSignalView:
    def __init__(self, controller):
        self.c = controller
        self.ui = controller.ui
        self.view = pg.GraphicsLayoutWidget()
        self.amplitude = self.view.addPlot(row=0, col=0)
        self.amplitude.addLegend()
        self.amplitude.setLabel('left', 'Амплитуда')
        self.amplitude.setLabel('bottom', 'Глубина', units='м')
        self.source = self.view.addPlot(row=1, col=0)
        self.source.setLabel('left', 'Значение')
        self.source.setLabel('bottom', 'Глубина', units='м')
        self.amplitude.setXLink(self.source)
        for plot in (self.amplitude, self.source):
            plot.showGrid(x=True, y=True)
        self.ui.plotStack.addWidget(self.view)
        self.ui.sourceSignalButton.toggled.connect(self.toggle)

    def leave(self):
        with QtCore.QSignalBlocker(self.ui.sourceSignalButton):
            self.ui.sourceSignalButton.setChecked(False)
        self.ui.sourceSignalButton.setText('Исходный сигнал')
        self.ui.plotStack.setCurrentWidget(self.ui.graphicsView)
        self.ui.editTools.setEnabled(True)
        self.c.curve_editor.update_status()

    def _source_key(self, identity, measurements, rows, original):
        token, _, label = identity.signal.strip().partition(' ')
        key = int(token) if token.isdecimal() else token
        if identity.revision is not None:
            return key if measurements.revision == identity.revision else None

        # A settings file has no live revision. Verify its saved depth axis
        # before matching the source against measurements open in this session.
        signals = measurements.signals
        if not np.array_equal(signals.loc[rows, 'depth'], original['depth']):
            return None

        if key == 'pdf':
            # Saved PDF labels do not identify their member channels.
            if ({'pdf_diff_result', 'pdf_func'} <= set(signals.columns) and 'func' in original and
                    np.allclose(signals.loc[rows, 'pdf_diff_result'], original['first_sig'], equal_nan=True) and
                    np.allclose(signals.loc[rows, 'pdf_func'], original['func'], equal_nan=True)):
                return key
            return None
        if not isinstance(key, int) or not label.strip():
            return None

        equipment = identity.equipment
        group, limit = (self.ui.new_device, 9) if equipment == 'new' else (self.ui.old_device, 13)
        matches = []
        for checkbox in group.findChildren(QtWidgets.QCheckBox):
            if not checkbox.isEnabled():
                continue
            number, _, current_label = checkbox.text().partition(' ')
            if not number.isdecimal():
                continue
            number = int(number)
            if key < limit and number < limit:
                if matches_channel_name(equipment, label, current_label):
                    matches.append(number)
            elif key >= limit and number >= limit and label.split() == current_label.split():
                function = str(number) + '_func'
                if (function in signals and 'func' in original and
                        np.allclose(signals.loc[rows, function], original['func'], equal_nan=True)):
                    matches.append(number)
        return matches[0] if len(matches) == 1 else None

    def toggle(self, enabled):
        if not enabled:
            self.leave()
            return
        original = self.c.state.interpretation.automatic_table
        if original is None or original.empty or not {'depth', 'first_sig'} <= set(original.columns):
            self.leave()
            return
        if self.c.curve_editor.gesture is not None:
            self.c.curve_editor.cancel()
        self.amplitude.clear()
        self.source.clear()
        self.source.setTitle('Сигнал цементограммы до ручных правок')
        self.source.plot(original['depth'].to_numpy(), original['first_sig'].to_numpy(),
                         pen=pg.mkPen('#D285AE', width=2))
        identity = self.c.state.interpretation.signal
        plotted = False
        if identity is not None:
            measurements = getattr(self.c.state, identity.equipment)
            signals = measurements.signals
            if 'depth' in signals:
                rows = signals['depth'].between(original['depth'].min(), original['depth'].max())
                key = self._source_key(identity, measurements, rows, original)
                columns = []
                if key == 'pdf':
                    columns = [('pdf_envelope', 'PDF', '#54B9E6'), ('pdf_func', 'Функция затухания', '#58CE87')]
                elif isinstance(key, int):
                    columns = [(key, 'Исходный сигнал', '#99AABB')]
                    if identity.equipment == 'new':
                        columns.append((str(key) + '_envelope', 'Огибающая', '#54B9E6'))
                    columns.append((str(key) + '_func', 'Функция затухания', '#58CE87'))
                for column, label, color in columns:
                    if column in signals and signals.loc[rows, column].notna().any():
                        self.amplitude.plot(signals.loc[rows, 'depth'].to_numpy(),
                                            signals.loc[rows, column].to_numpy(),
                                            pen=pg.mkPen(color, width=1.5), name=label)
                        plotted = True
        title = identity.signal if identity is not None else self.ui.name_cement.text()
        self.view.setToolTip(title)
        self.amplitude.setTitle('Исходный сигнал' if plotted else 'Исходные измерения недоступны')
        self.amplitude.enableAutoRange()
        self.source.enableAutoRange()
        self.ui.plotStack.setCurrentWidget(self.view)
        self.ui.sourceSignalButton.setText('К цементограмме')
        self.ui.editTools.setEnabled(False)
        self.c.curve_editor.update_status()
