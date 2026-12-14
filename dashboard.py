"""Distance Calculator - desktop dashboard (PySide6 / Qt).

Left:  live camera (or video) view with boxes, trails and the distance between the two
       selected targets. Click a box to select it, click again to unselect.
Right: every object that passed in front of the camera, with its class, whether it is
       still in view, how many seconds it stayed in view, and its minimum / maximum
       distance to the camera. Below it, the list of approach events.

Run:  python dashboard.py                 (webcam 0)
      python dashboard.py --source data/demo_approach.mp4
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import venv_bootstrap  # noqa: F401  (global Python ile başlatılırsa .venv ile yeniden başlatır)

import cv2
from PySide6.QtCore import QObject, QPoint, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QLabel, QListWidget,
                               QMainWindow, QMessageBox, QSizePolicy, QSplitter, QStatusBar,
                               QTableWidget, QTableWidgetItem, QToolBar, QVBoxLayout, QWidget)

from distance_calculator.config import PROJECT_ROOT
from distance_calculator.drawing import imwrite
from distance_calculator.pipeline import FrameProcessor, open_source, source_fps

APP_TITLE = "Distance Calculator - Dashboard"

# Modern masaüstü teması (Windows 11 / Fluent havası). Koyu varsayılan, açık tema araç çubuğundan.
THEMES = {
    "dark": dict(bg="#0b0d12", surface="#141821", surface2="#1b2030", border="#262c3b", text="#e6e9f0",
                 muted="#8a93a6", accent="#4c8dff", accent_hover="#6aa1ff", accent_text="#ffffff",
                 video="#05060a", ok="#34d399", warn="#fbbf24", danger="#f87171", left="#8a93a6"),
    "light": dict(bg="#f3f4f7", surface="#ffffff", surface2="#f7f8fb", border="#e2e5ec", text="#1c2230",
                  muted="#6b7385", accent="#2563eb", accent_hover="#3b74f0", accent_text="#ffffff",
                  video="#11131a", ok="#059669", warn="#d97706", danger="#dc2626", left="#6b7385"),
}


def make_style(t: dict) -> str:
    return f"""
QMainWindow, QWidget {{ background: {t['bg']}; color: {t['text']}; font-family: 'Segoe UI Variable Text', 'Segoe UI';
                        font-size: 10pt; }}
QToolBar {{ background: {t['surface']}; border: none; border-bottom: 1px solid {t['border']}; spacing: 8px; padding: 8px 10px; }}
QToolBar QLabel {{ background: transparent; color: {t['muted']}; }}
QToolBar QToolButton {{ background: {t['surface2']}; color: {t['text']}; border: 1px solid {t['border']};
                        border-radius: 8px; padding: 6px 14px; }}
QToolBar QToolButton:hover {{ border-color: {t['accent']}; }}
QToolBar QToolButton:checked {{ background: {t['surface2']}; border: 1px solid {t['accent']}; color: {t['accent']}; }}
QToolBar QToolButton:disabled {{ color: {t['muted']}; background: {t['surface']}; border-color: {t['border']}; }}
QToolBar QToolButton#primary {{ background: {t['accent']}; color: {t['accent_text']}; border: none; font-weight: 600; }}
QToolBar QToolButton#primary:hover {{ background: {t['accent_hover']}; }}
QToolBar QToolButton#primary:disabled {{ background: {t['surface2']}; color: {t['muted']}; }}
QComboBox {{ background: {t['surface2']}; border: 1px solid {t['border']}; border-radius: 8px; padding: 5px 10px;
             min-width: 160px; }}
QComboBox QAbstractItemView {{ background: {t['surface']}; border: 1px solid {t['border']};
                               selection-background-color: {t['accent']}; }}
QLabel#appTitle {{ font-size: 12pt; font-weight: 700; color: {t['text']}; background: transparent; padding-right: 12px; }}
QLabel#title {{ font-size: 10.5pt; font-weight: 600; color: {t['text']}; padding: 6px 2px 4px 2px; }}
QLabel#video {{ background: {t['video']}; border: 1px solid {t['border']}; border-radius: 10px; color: {t['muted']}; }}
QFrame#card {{ background: {t['surface']}; border: 1px solid {t['border']}; border-left: 3px solid {t['accent']};
               border-radius: 10px; }}
QFrame#card QLabel {{ background: transparent; }}
QLabel#cardValue {{ font-size: 20pt; font-weight: 600; color: {t['text']}; }}
QLabel#cardLabel {{ color: {t['muted']}; font-size: 9pt; }}
QTableWidget {{ background: {t['surface']}; alternate-background-color: {t['surface2']}; gridline-color: transparent;
                border: 1px solid {t['border']}; border-radius: 10px; selection-background-color: {t['accent']};
                selection-color: {t['accent_text']}; }}
QTableWidget::item {{ padding: 4px; border-bottom: 1px solid {t['border']}; }}
QHeaderView::section {{ background: {t['surface']}; color: {t['muted']}; border: none;
                        border-bottom: 1px solid {t['border']}; padding: 8px 4px; font-weight: 600; font-size: 9pt; }}
QListWidget {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 10px; padding: 4px;
               font-family: 'Cascadia Mono', Consolas; font-size: 9pt; }}
QListWidget::item {{ padding: 3px 4px; }}
QStatusBar {{ background: {t['surface']}; color: {t['muted']}; border-top: 1px solid {t['border']}; }}
QSplitter::handle {{ background: {t['bg']}; width: 6px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t['border']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t['border']}; border-radius: 4px; min-width: 30px; }}
QMessageBox, QFileDialog {{ background: {t['surface']}; }}
"""


STYLE = make_style(THEMES["dark"])

COLUMNS = ["ID", "Class", "Status", "In view (s)", "Min dist (m)", "Max dist (m)", "Approached"]


class VideoWorker(QObject):
    """Reads frames and runs the processing pipeline in a background thread."""

    frame_ready = Signal(QImage, float, int)       # görüntü, fps, karedeki nesne sayısı
    pair_changed = Signal(object)                  # PairMeasurement veya None
    event = Signal(str)
    failed = Signal(str)
    finished = Signal(str)                         # log klasörü

    def __init__(self, source: str, model: str, conf: float, show_trails: bool = True,
                 vocabulary: str = "list"):
        super().__init__()
        self.vocabulary = vocabulary
        self.show_trails = show_trails
        self.source = source
        self.model = model
        self.conf = conf
        self.processor: FrameProcessor | None = None
        self._running = True

    def stop(self):
        self._running = False

    @Slot()
    def run(self):
        log_dir = ""
        cap = None
        try:
            self.processor = FrameProcessor(self.model, conf=self.conf, vocabulary=self.vocabulary)
            self.processor.logger.on_event = self.event.emit
            self.processor.show_trails = self.show_trails
            cap, is_live = open_source(self.source)
            fps_src = source_fps(cap)
            frame_idx, fps = 0, 0.0
            t_start = time.monotonic()
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    break
                tic = time.monotonic()
                t_now = (tic - t_start) if is_live else frame_idx / fps_src
                result = self.processor.process(frame, frame_idx, t_now)
                frame_idx += 1
                fps = 0.9 * fps + 0.1 / max(time.monotonic() - tic, 1e-6)

                rgb = cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                self.last_annotated = result.annotated
                self.frame_ready.emit(image, fps, len(result.detections))
                self.pair_changed.emit(result.pair)
                if not is_live:
                    # Video dosyasını gerçek hızında oynat
                    time.sleep(max(0.0, 1.0 / fps_src - (time.monotonic() - tic)))
        except Exception as exc:  # GUI'de mesaj olarak göster
            self.failed.emit(str(exc))
        finally:
            if cap is not None:
                cap.release()
            if self.processor is not None:
                log_dir = str(self.processor.close())
            self.finished.emit(log_dir)


class StatCard(QFrame):
    def __init__(self, label: str):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        self.value = QLabel("-")
        self.value.setObjectName("cardValue")
        caption = QLabel(label)
        caption.setObjectName("cardLabel")
        layout.addWidget(self.value)
        layout.addWidget(caption)

    def set(self, text: str):
        self.value.setText(text)


class VideoView(QLabel):
    """Shows the frame scaled to fit and maps mouse clicks back to frame pixels."""

    clicked = Signal(int, int)

    def __init__(self):
        super().__init__("Press Start to open the camera")
        self.setObjectName("video")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._frame_size = None
        self._shown_rect = None

    def show_image(self, image: QImage):
        self._frame_size = (image.width(), image.height())
        pix = QPixmap.fromImage(image).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.SmoothTransformation)
        x = (self.width() - pix.width()) // 2
        y = (self.height() - pix.height()) // 2
        self._shown_rect = (x, y, pix.width(), pix.height())
        self.setPixmap(pix)

    def mousePressEvent(self, event):
        if not self._frame_size or not self._shown_rect:
            return
        x, y, w, h = self._shown_rect
        pos: QPoint = event.position().toPoint()
        if not (x <= pos.x() < x + w and y <= pos.y() < y + h):
            return
        # Ekrandaki tıklama noktasını orijinal kare koordinatına çevir
        fx = int((pos.x() - x) * self._frame_size[0] / w)
        fy = int((pos.y() - y) * self._frame_size[1] / h)
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(fx, fy)
        elif event.button() == Qt.MouseButton.RightButton:
            self.clicked.emit(-1, -1)


class Dashboard(QMainWindow):
    def __init__(self, source: str, model: str, conf: float):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1400, 820)
        self.model = model
        self.conf = conf
        self.thread: QThread | None = None
        self.worker: VideoWorker | None = None
        self.last_log_dir: str | None = None
        self.video_file: str | None = None

        # ---------------------------------------------------------------- toolbar
        bar = QToolBar("Main")
        bar.setMovable(False)
        self.addToolBar(bar)
        app_title = QLabel("Distance Calculator")
        app_title.setObjectName("appTitle")
        bar.addWidget(app_title)
        bar.addWidget(QLabel("Source"))
        self.source_box = QComboBox()
        self.source_box.addItems(["Webcam 0", "Webcam 1", "Video file..."])
        if not str(source).isdigit():
            self.video_file = source
            self.source_box.addItem(Path(source).name)
            self.source_box.setCurrentIndex(3)
        elif source == "1":
            self.source_box.setCurrentIndex(1)
        self.source_box.activated.connect(self._on_source_chosen)
        bar.addWidget(self.source_box)
        bar.addWidget(QLabel("Objects"))
        # Any object: ~4600 isim tanıyan model; My list: sadece config/classes.txt (daha hızlı karar, daha az etiket)
        self.vocab_box = QComboBox()
        self.vocab_box.addItems(["Object list (classes.txt)", "Any object (4600 names)"])
        bar.addWidget(self.vocab_box)
        self.act_start = QAction("▶  Start", self, triggered=self.start)
        self.act_stop = QAction("■  Stop", self, triggered=self.stop)
        self.act_clear = QAction("Clear selection", self, triggered=self.clear_selection)
        self.act_shot = QAction("Snapshot", self, triggered=self.snapshot)
        self.act_logs = QAction("Open logs", self, triggered=self.open_logs)
        for act in (self.act_start, self.act_stop, self.act_clear, self.act_shot, self.act_logs):
            bar.addAction(act)
        bar.widgetForAction(self.act_start).setObjectName("primary")
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        spacer.setStyleSheet("background: transparent;")
        bar.addWidget(spacer)
        # Turuncu çizgiler: her nesnenin merkezinin son karelerde izlediği yol (iz / trail)
        self.act_trails = QAction("Trails", self, checkable=True, checked=True, triggered=self._toggle_trails)
        self.act_trails.setToolTip("Show the path each object followed (orange lines)")
        self.act_theme = QAction("Light theme", self, checkable=True, triggered=self._toggle_theme)
        bar.addAction(self.act_trails)
        bar.addAction(self.act_theme)
        self.theme = THEMES["dark"]
        self.act_stop.setEnabled(False)

        # ---------------------------------------------------------------- left: video + cards
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 4, 8)
        title = QLabel("Camera")
        title.setObjectName("title")
        left_layout.addWidget(title)
        self.video = VideoView()
        self.video.clicked.connect(self._on_video_click)
        left_layout.addWidget(self.video, 1)

        cards = QGridLayout()
        self.card_in_view = StatCard("Objects in view")
        self.card_total = StatCard("Objects passed")
        self.card_approaching = StatCard("Approaching now")
        self.card_pair = StatCard("Selected pair distance")
        for i, card in enumerate((self.card_in_view, self.card_total, self.card_approaching, self.card_pair)):
            cards.addWidget(card, 0, i)
        left_layout.addLayout(cards)

        # ---------------------------------------------------------------- right: table + events
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 8, 8, 8)
        t1 = QLabel("Objects that passed the camera")
        t1.setObjectName("title")
        right_layout.addWidget(t1)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        # Sütunlar paneli doldursun, yatay kaydırma çubuğu çıkmasın
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setWordWrap(True)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap)
        right_layout.addWidget(self.table, 3)
        t2 = QLabel("Approach events")
        t2.setObjectName("title")
        right_layout.addWidget(t2)
        self.events = QListWidget()
        right_layout.addWidget(self.events, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([820, 580])
        self.setCentralWidget(splitter)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready")

        # Tabloyu her karede değil, saniyede 4 kez yenile (arayüz akıcı kalsın)
        self.table_timer = QTimer(self, interval=250, timeout=self.refresh_table)

    # ---------------------------------------------------------------- source / start / stop
    def _on_source_chosen(self, index: int):
        if self.source_box.itemText(index) == "Video file...":
            path, _ = QFileDialog.getOpenFileName(self, "Choose a video", str(PROJECT_ROOT / "data"),
                                                  "Videos (*.mp4 *.avi *.mov *.mkv)")
            if path:
                self.video_file = path
                if self.source_box.count() > 3:
                    self.source_box.removeItem(3)
                self.source_box.addItem(Path(path).name)
                self.source_box.setCurrentIndex(3)
            else:
                self.source_box.setCurrentIndex(0)

    def _current_source(self) -> str:
        index = self.source_box.currentIndex()
        if index >= 3 and self.video_file:
            return self.video_file
        return "1" if index == 1 else "0"

    def start(self):
        if self.thread is not None:
            return
        self.table.setRowCount(0)
        self.events.clear()
        self.thread = QThread(self)
        self.worker = VideoWorker(self._current_source(), self.model, self.conf,
                                  show_trails=self.act_trails.isChecked(),
                                  vocabulary="list" if self.vocab_box.currentIndex() == 0 else "anything")
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.pair_changed.connect(self._on_pair)
        self.worker.event.connect(self._on_event)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self.thread.start()
        self.table_timer.start()
        self.act_start.setEnabled(False)
        self.act_stop.setEnabled(True)
        self.source_box.setEnabled(False)
        self.vocab_box.setEnabled(False)
        self.status.showMessage("Loading the model and opening the source ...")

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.status.showMessage("Stopping ...")

    @Slot(str)
    def _on_finished(self, log_dir: str):
        self.refresh_table()
        self.table_timer.stop()
        if self.thread:
            self.thread.quit()
            self.thread.wait()
        self.thread = None
        self.worker = None
        self.last_log_dir = log_dir or self.last_log_dir
        self.act_start.setEnabled(True)
        self.act_stop.setEnabled(False)
        self.source_box.setEnabled(True)
        self.vocab_box.setEnabled(True)
        self.status.showMessage(f"Stopped. Logs saved to {log_dir}" if log_dir else "Stopped.")

    @Slot(str)
    def _on_failed(self, message: str):
        QMessageBox.warning(self, APP_TITLE, message)

    # ---------------------------------------------------------------- live updates
    @Slot(QImage, float, int)
    def _on_frame(self, image: QImage, fps: float, n_objects: int):
        self.video.show_image(image)
        self.card_in_view.set(str(n_objects))
        if self.worker and self.worker.processor:
            tr = self.worker.processor.tracker
            device = "GPU" if tr.on_gpu else "CPU"
            hands = "on" if tr.hands is not None and tr.hands.available else "off"
            self.status.showMessage(f"FPS {fps:4.1f}   |   {tr.model_name} on {device}, hand detection {hands}"
                                    f"   |   logging to {self.worker.processor.logger.dir}")

    @Slot(object)
    def _on_pair(self, pair):
        if pair is None:
            self.card_pair.set("-")
        elif pair.physical_m is not None:
            self.card_pair.set(f"{pair.physical_m:.2f} m  ({pair.pixel_distance:.0f} px)")
        else:
            self.card_pair.set(f"{pair.pixel_distance:.0f} px")

    @Slot(str)
    def _on_event(self, message: str):
        self.events.insertItem(0, message.strip())

    def _on_video_click(self, x: int, y: int):
        if not (self.worker and self.worker.processor):
            return
        selector = self.worker.processor.selector
        if x < 0:
            selector.clear()
        else:
            selector.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)

    def refresh_table(self):
        if not (self.worker and self.worker.processor):
            return
        monitor = self.worker.processor.monitor
        records = monitor.all_records()
        records.reverse()  # en yeni nesne en üstte
        self.table.setRowCount(len(records))
        approaching = 0
        for row, rec in enumerate(records):
            in_view = monitor.is_visible(rec)
            if in_view and rec.state == "APPROACHING":
                approaching += 1
            closest, farthest = rec.closest, rec.farthest
            values = [
                str(rec.track_id),
                rec.class_name,
                ("Approaching" if rec.state == "APPROACHING" else "In view") if in_view else "Left",
                f"{rec.duration:.1f}",
                f"{closest.distance_m:.2f}" if closest else "n/a",
                f"{farthest.distance_m:.2f}" if farthest else "n/a",
                "Yes" if rec.approach_events else "No",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col != 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 2:
                    t = self.theme
                    item.setForeground(QColor(t["danger"]) if value == "Approaching"
                                       else QColor(t["ok"]) if value == "In view" else QColor(t["left"]))
                if col == 6 and value == "Yes":
                    item.setForeground(QColor(self.theme["warn"]))
                self.table.setItem(row, col, item)
        self.card_total.set(str(len(records)))
        self.card_approaching.set(str(approaching))

    def _toggle_trails(self, checked: bool):
        if self.worker and self.worker.processor:
            self.worker.processor.show_trails = checked

    def _toggle_theme(self, checked: bool):
        self.theme = THEMES["light" if checked else "dark"]
        QApplication.instance().setStyleSheet(make_style(self.theme))
        self.refresh_table()

    # ---------------------------------------------------------------- tools
    def clear_selection(self):
        if self.worker and self.worker.processor:
            self.worker.processor.selector.clear()

    def snapshot(self):
        if not (self.worker and self.worker.processor and getattr(self.worker, "last_annotated", None) is not None):
            return
        path = self.worker.processor.logger.dir / f"snapshot_{time.strftime('%H%M%S')}.png"
        imwrite(path, self.worker.last_annotated)
        self.status.showMessage(f"Saved {path}")

    def open_logs(self):
        folder = (self.worker.processor.logger.dir if self.worker and self.worker.processor
                  else self.last_log_dir or PROJECT_ROOT / "logs")
        Path(folder).mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(str(folder))

    def closeEvent(self, event):
        # Pencere kapanırken kamerayı bırak ve logları kaydet
        if self.worker:
            self.worker.stop()
        if self.thread:
            self.thread.quit()
            self.thread.wait(5000)
        event.accept()


def main():
    p = argparse.ArgumentParser(description="Distance Calculator dashboard")
    p.add_argument("--source", default="0", help="webcam index or video file")
    p.add_argument("--model", default="auto", help="auto = yolo11m on GPU, yolo11s on CPU")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--autostart", action="store_true", help="start immediately")
    args = p.parse_args()

    app = QApplication([])
    app.setStyleSheet(STYLE)
    app.setStyle("Fusion")  # stil sayfasının her Windows sürümünde aynı görünmesi için
    app.setFont(QFont("Segoe UI", 10))
    window = Dashboard(args.source, args.model, args.conf)
    window.show()
    if args.autostart:
        window.start()
    app.exec()


if __name__ == "__main__":
    main()
