"""PyQt6 UI dark theme and mouse wheel guard."""
from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtWidgets import QAbstractSpinBox, QComboBox, QSlider

_GUARDED = (QAbstractSpinBox, QComboBox, QSlider)


class WheelGuard(QObject):
    """Prevents accidental value changes via mouse wheel on SpinBox/ComboBox/Slider."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and isinstance(obj, _GUARDED):
            event.ignore()
            return True
        return False


APP_QSS = """
QWidget {
    background-color: #2B3038;
    color: #E5EAF1;
    font-family: "Segoe UI";
    font-size: 10pt;
}
QMainWindow, QTabWidget::pane {
    background-color: #2B3038;
    border: none;
}
QTabWidget::tab-bar { left: 8px; }
QTabBar::tab {
    background: #343B45;
    color: #B4BECC;
    padding: 8px 18px;
    border: 1px solid #4B5665;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    margin-right: 3px;
    font-weight: 600;
    font-size: 9.5pt;
}
QTabBar::tab:selected {
    background: #3B434E;
    color: #E5EAF1;
    border-bottom: 2px solid #69A9F5;
}
QTabBar::tab:hover:!selected { background: #3B434E; }
QGroupBox {
    background-color: #343B45;
    border: 1px solid #4B5665;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 8px 10px;
    font-weight: 600;
    font-size: 10pt;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    top: 0px;
    padding: 0 6px;
    color: #69A9F5;
    font-weight: 600;
    letter-spacing: 0.4px;
}
QComboBox, QDoubleSpinBox, QLineEdit, QSpinBox {
    background-color: #2B313A;
    border: 1px solid #4B5665;
    border-radius: 6px;
    padding: 5px 8px;
    min-height: 20px;
    color: #E5EAF1;
    selection-background-color: #2f5a8f;
}
QComboBox:hover, QDoubleSpinBox:hover, QLineEdit:hover, QSpinBox:hover {
    border-color: #69A9F5;
}
QComboBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QSpinBox:focus {
    border-color: #69A9F5;
    background-color: #2e3540;
}
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background-color: #2B313A;
    border: 1px solid #4B5665;
    selection-background-color: #2f5a8f;
    color: #E5EAF1;
    outline: none;
}
QTableWidget {
    background-color: #252A32;
    alternate-background-color: #2B313A;
    gridline-color: #3E4754;
    border: 1px solid #4B5665;
    border-radius: 6px;
    color: #E5EAF1;
}
QHeaderView::section {
    background-color: #343B45;
    color: #B4BECC;
    padding: 4px 6px;
    border: 1px solid #4B5665;
    font-weight: 600;
}
QPushButton {
    background-color: #3B434E;
    color: #E5EAF1;
    border: 1px solid #4B5665;
    border-radius: 6px;
    padding: 5px 12px;
    min-height: 22px;
    font-weight: 600;
    font-size: 9.5pt;
}
QPushButton:hover { background-color: #434c58; border-color: #69A9F5; }
QPushButton:pressed { background-color: #2e3540; }
QPushButton:disabled { background-color: #2f3540; color: #6f7987; border-color: #3b434e; }
QPushButton#btn_run {
    background-color: #45B881; border-color: #45B881; color: #0f2419;
}
QPushButton#btn_run:hover { background-color: #54c78f; }
QPushButton#btn_run:pressed { background-color: #3aa572; }
QPushButton#btn_stop {
    background-color: #E56B70; border-color: #E56B70; color: #2b0f10;
}
QPushButton#btn_stop:hover { background-color: #ea7d82; }
QPushButton#btn_stop:pressed { background-color: #d55b60; }
QPlainTextEdit, QTextEdit {
    background-color: #232830;
    border: 1px solid #4B5665;
    border-radius: 6px;
    color: #E5EAF1;
    font-family: "Consolas";
    font-size: 9.5pt;
    padding: 5px;
}
QLabel { background: transparent; font-size: 9.5pt; }
QSplitter::handle { background: #2B3038; }
QScrollBar:vertical { background: #2B3038; width: 10px; border: none; }
QScrollBar::handle:vertical { background: #4B5665; border-radius: 5px; min-height: 20px; }
QScrollBar::handle:vertical:hover { background: #69A9F5; }
QScrollBar:horizontal { background: #2B3038; height: 10px; border: none; }
QScrollBar::handle:horizontal { background: #4B5665; border-radius: 5px; min-height: 20px; }
"""
