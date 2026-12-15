"""Türk Mutfağı Tanıma — PySide6 masaüstü uygulaması (çerçevesiz pencere, çini/Selçuklu motifli).

Girdi yolları: dosya aç, panodan yapıştır (Ctrl+V), URL'den aç, sürükle-bırak,
kamera (canlı tahmin dahil). Bölümler: Tanı, Model nasıl çalışıyor, Sonuçlar, Günlük.

Çalıştırma:  python -m app.desktop_app [--run <koşu_adı>]
"""
from __future__ import annotations

import csv
import numpy as np
import json
import math
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (QAction, QBrush, QColor, QConicalGradient, QFont, QFontMetrics, QImage,
                           QKeySequence, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap)
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QFrame, QGraphicsDropShadowEffect,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSizeGrip, QSizePolicy, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image  # noqa: E402

from app import motifs as mo  # noqa: E402
from app import widgets as W  # noqa: E402
from app.dish_info import DISH_INFO  # noqa: E402
from src.config import ARTIFACTS, LOGS  # noqa: E402
from src.log import log_note  # noqa: E402
from src.predict import Predictor, load_image  # noqa: E402

COBALT, TURQ, RED, GOLD, CREAM, INK = "#0B5A5E", "#12A8A4", "#D7192D", "#C9A24B", "#FBF5E9", "#1E2A32"
SERIF = "'DM Serif Display', Georgia, 'Times New Roman', serif"
SANS = "Lato"
RADIUS = 18

QSS = f"""
QLabel {{ color: {INK}; font-size: 14px; }}
QCheckBox {{ color: {INK}; font-size: 14px; spacing: 9px; }}
QCheckBox::indicator {{ width: 20px; height: 20px; border: 2px solid {TURQ}; border-radius: 6px; background: white; }}
QCheckBox::indicator:checked {{ background: {TURQ}; }}
QCheckBox::indicator:disabled {{ border-color: #c9c2b0; }}
QPushButton {{ background: {TURQ}; color: white; border: none; padding: 11px 18px; border-radius: 10px;
              font-weight: 700; font-size: 14px; }}
QPushButton:hover {{ background: #0F948F; }}
QPushButton:pressed {{ background: #0A7C7C; }}
QPushButton:disabled {{ background: #e3dccb; color: #fbf7ec; }}
QPushButton#accent {{ background: {RED}; color: white; }}
QPushButton#accent:hover {{ background: #BA1224; }}
QPushButton#accent:pressed {{ background: #9C0F1E; }}
QPushButton#accent:disabled {{ background: #e3dccb; color: #fbf7ec; }}
QLineEdit {{ background: white; border: 2px solid #e2d9c2; border-radius: 10px; padding: 8px 10px; color: {INK}; }}
QLineEdit:focus {{ border-color: {TURQ}; }}
QTableWidget {{ background: white; alternate-background-color: #fbf6ea; gridline-color: transparent; border: none; color: {INK}; }}
QHeaderView::section {{ background: {TURQ}; color: white; padding: 7px; border: none; font-weight: 700; }}
QTextBrowser {{ background: white; border: none; color: {INK}; font-size: 14px; }}
QFrame#card {{ background: white; border: none; border-radius: 20px; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #cfc3a4; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
"""


def pil_to_pixmap(img: Image.Image) -> QPixmap:
    img = img.convert("RGB")
    data = img.tobytes("raw", "RGB")
    qi = QImage(data, img.width, img.height, 3 * img.width, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qi)


def qimage_to_pil(qi: QImage) -> Image.Image:
    qi = qi.convertToFormat(QImage.Format_RGB888)
    return Image.frombuffer("RGB", (qi.width(), qi.height()), bytes(qi.constBits()), "raw", "RGB",
                            qi.bytesPerLine(), 1)


def card(inner_layout, shadow: bool = True) -> QFrame:
    return W.make_card(inner_layout, (20, 18, 20, 18))


def font(px: int, bold=False, italic=False, serif=False) -> QFont:
    f = QFont("DM Serif Display") if serif else QFont(SANS)
    f.setPixelSize(px)
    f.setBold(bold and not serif)
    f.setItalic(italic)
    return f


def section_title(text: str, sub: str = "") -> QWidget:
    return W.card_title(text, sub)


# ------------------------------------------------------------------ tahmin bileşenleri
class ImageView(QWidget):
    """Fotoğraf alanı.

    Sade tasarım: çerçeve/yıldız yok. Görüntü, kendisinin bulanık-koyu arka planı
    üzerinde 'sığdır' ile gösterilir; küçük fotoğraflar en fazla UPSCALE_CAP kat
    büyütülür (aşırı büyütme pikselleşmenin asıl sebebiydi) ve cihaz piksel
    oranına göre yüksek kalitede (Lanczos/bikübik) yeniden örneklenir.
    Boşken çini deseni ve kesikli bırakma alanı gösterilir.
    """
    UPSCALE_CAP = 1.6
    PAD = 22

    def __init__(self):
        super().__init__()
        self.setMinimumSize(430, 340)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._img: Image.Image | None = None
        self._live: QImage | None = None
        self._cache = None  # (anahtar, arka plan, ön plan)

    def show_pil(self, img: Image.Image):
        self._live = None
        self._img = img.convert("RGB")
        self._cache = None
        self.update()

    def show_live(self, qi: QImage):
        """Kamera önizlemesi: bulanık arka plan / yeniden örnekleme yok, doğrudan çizilir (akıcı)."""
        self._live = qi
        self._img = None
        self._cache = None
        self.update()

    # ---- yüksek kaliteli yeniden örnekleme (PIL) -> QPixmap (dpr'ye duyarlı)
    def _render(self, w: int, h: int, dpr: float):
        from PIL import ImageFilter
        img = self._img
        W, H = max(1, int(w * dpr)), max(1, int(h * dpr))
        iw, ih = img.size
        # arka plan: kapla (cover) -> küçült -> bulanıklaştır -> büyüt -> lacivert ile karart
        k = max(W / iw, H / ih)
        sw, sh = max(1, int(iw * k / 6)), max(1, int(ih * k / 6))
        small = img.resize((sw, sh), Image.BILINEAR)
        l, t = max(0, (sw - W // 6) // 2), max(0, (sh - H // 6) // 2)
        small = small.crop((l, t, l + max(1, W // 6), t + max(1, H // 6)))
        bg = small.filter(ImageFilter.GaussianBlur(4)).resize((W, H), Image.BICUBIC)
        bg = Image.blend(bg, Image.new("RGB", (W, H), (22, 48, 58)), 0.45)
        # ön plan: sığdır, yükseltme tavanı var
        pad = self.PAD * dpr
        fit = min((W - 2 * pad) / iw, (H - 2 * pad) / ih)
        sc = min(fit, self.UPSCALE_CAP * dpr)
        fw, fh = max(1, int(iw * sc)), max(1, int(ih * sc))
        fg = img.resize((fw, fh), Image.LANCZOS if sc < 1 else Image.BICUBIC)
        if sc > 1.05:
            fg = fg.filter(ImageFilter.UnsharpMask(radius=1.4, percent=55, threshold=2))
        out = []
        for im in (bg, fg):
            pm = pil_to_pixmap(im)
            pm.setDevicePixelRatio(dpr)
            out.append(pm)
        return out

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 16, 16)
        p.setClipPath(clip)
        if self._live is not None:
            p.fillRect(rect, QColor(22, 48, 58))
            p.setRenderHint(QPainter.SmoothPixmapTransform, False)
            iw, ih = self._live.width(), self._live.height()
            sc = min((rect.width() - 24) / iw, (rect.height() - 24) / ih)
            tw, th = iw * sc, ih * sc
            p.drawImage(QRectF(rect.center().x() - tw / 2, rect.center().y() - th / 2, tw, th), self._live)
            return
        if self._img is None:
            p.fillRect(rect, QColor("#FFFDF7"))
            mo.tile_pattern(p, rect, 54, QColor(20, 39, 95, 14), QColor(26, 166, 166, 26))
            mo.draw_tulip(p, rect.center().x(), rect.center().y() - 26, 120)
            p.setFont(font(19, bold=True, serif=True))
            p.setPen(QColor(mo.COBALT))
            p.drawText(QRectF(rect.left(), rect.center().y() + 46, rect.width(), 30), Qt.AlignCenter,
                       "Bir yemek fotoğrafı bırakın")
            p.setFont(font(13))
            p.setPen(QColor("#7a705a"))
            p.drawText(QRectF(rect.left(), rect.center().y() + 76, rect.width(), 24), Qt.AlignCenter,
                       "sürükleyin, yapıştırın ya da aşağıdan seçin")
            p.setClipping(False)
            p.setBrush(Qt.NoBrush)
            pen = QPen(QColor(26, 166, 166, 150), 1.6, Qt.DashLine)
            p.setPen(pen)
            p.drawRoundedRect(rect.adjusted(9, 9, -9, -9), 12, 12)
            return
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), round(dpr, 2), id(self._img))
        if self._cache is None or self._cache[0] != key:
            bg, fg = self._render(self.width(), self.height(), dpr)
            self._cache = (key, bg, fg)
        _, bg, fg = self._cache
        p.drawPixmap(0, 0, bg)
        fwl, fhl = fg.width() / dpr, fg.height() / dpr
        x, y = (self.width() - fwl) / 2, (self.height() - fhl) / 2
        fr = QRectF(x, y, fwl, fhl)
        # yumuşak gölge
        p.setPen(Qt.NoPen)
        for i, a in enumerate((10, 14, 18, 22)):
            g = 10 - i * 2.5
            p.setBrush(QColor(0, 0, 0, a))
            p.drawRoundedRect(fr.adjusted(-g, -g + 5, g, g + 5), 12 + g, 12 + g)
        fp = QPainterPath()
        fp.addRoundedRect(fr, 10, 10)
        p.setClipPath(fp)
        p.drawPixmap(QPointF(x, y), fg)
        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 70), 1))
        p.drawRoundedRect(fr, 10, 10)


class ResultHero(QWidget):
    """Ana tahmin: büyük yemek adı + güven halkası (animasyonlu)."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(168)
        self.name = ""
        self.prob = 0.0
        self.shown = 0.0
        self.unknown = False
        self.n_classes = 25
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(650)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self._tick)

    def _tick(self, v):
        self.shown = float(v)
        self.update()

    def set_unknown(self, nearest: str, prob: float):
        """'Tanımıyorum' durumu: model bildiği yemeklerden birine yeterince benzetemedi."""
        self.anim.stop()
        self.name, self.prob, self.unknown = nearest, prob, True
        self.update()

    def set_result(self, name: str, prob: float):
        self.unknown = False
        self.name, self.prob = name, prob
        self.anim.stop()
        self.anim.setStartValue(self.shown if self.name else 0.0)
        self.anim.setEndValue(prob)
        self.anim.start()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        if not self.name:
            mo.draw_tulip(p, 62, 84, 110)
            p.setFont(font(22, bold=True, serif=True))
            p.setPen(QColor(mo.COBALT))
            p.drawText(QRectF(130, 52, w - 130, 34), Qt.AlignLeft | Qt.AlignVCenter, "Henüz tahmin yok")
            p.setFont(font(13))
            p.setPen(QColor("#7a705a"))
            p.drawText(QRectF(130, 86, w - 130, 22), Qt.AlignLeft | Qt.AlignVCenter, "Bir fotoğraf seçtiğinizde sonuç burada görünür.")
            return
        if self.unknown:
            p.setFont(font(11, bold=True))
            p.setPen(QColor(mo.RED))
            f = p.font(); f.setLetterSpacing(QFont.AbsoluteSpacing, 2.2); p.setFont(f)
            p.drawText(QRectF(0, 0, w, 18), Qt.AlignLeft | Qt.AlignVCenter, "SONUÇ")
            p.setFont(font(38, bold=True, serif=True))
            p.setPen(QColor(mo.RED))
            p.drawText(QRectF(0, 20, w, 62), Qt.AlignLeft | Qt.AlignVCenter, "Tanımıyorum")
            p.setPen(QPen(mo.GOLD, 1.4))
            p.drawLine(QPointF(2, 94), QPointF(w - 20, 94))
            mo.draw_diamond(p, 2, 94, 4, mo.GOLD)
            p.setFont(font(13))
            p.setPen(QColor("#5b5340"))
            p.drawText(QRectF(0, 104, w, 22), Qt.AlignLeft | Qt.AlignVCenter,
                       f"Bu görüntü bildiğim {self.n_classes} yemekten birine benzemiyor.")
            p.setFont(font(12))
            p.setPen(QColor("#8a806a"))
            p.drawText(QRectF(0, 128, w, 20), Qt.AlignLeft | Qt.AlignVCenter,
                       f"En yakın tahmin (güvenilmez): {self.name} · %{self.prob*100:.0f}")
            return
        gx, gy, gr = w - 78, 84, 62
        # etiket
        p.setFont(font(11, bold=True))
        p.setPen(QColor(mo.GOLD).darker(115))
        f = p.font(); f.setLetterSpacing(QFont.AbsoluteSpacing, 2.2); p.setFont(f)
        p.drawText(QRectF(0, 0, w - 170, 18), Qt.AlignLeft | Qt.AlignVCenter, "EN OLASI YEMEK")
        # ad: sığana kadar küçült
        size = 40
        maxw = w - 190
        while size > 18 and QFontMetrics(font(size, bold=True, serif=True)).horizontalAdvance(self.name) > maxw:
            size -= 2
        p.setFont(font(size, bold=True, serif=True))
        p.setPen(QColor(mo.COBALT))
        p.drawText(QRectF(0, 20, maxw, 64), Qt.AlignLeft | Qt.AlignVCenter, self.name)
        # ayraç
        p.setPen(QPen(mo.GOLD, 1.4))
        p.drawLine(QPointF(2, 94), QPointF(maxw - 20, 94))
        mo.draw_diamond(p, 2, 94, 4, mo.GOLD)
        # güven etiketi
        if self.prob >= 0.8:
            lab, col = "Yüksek güven", QColor(mo.GREEN)
        elif self.prob >= 0.5:
            lab, col = "Orta güven", QColor("#B8860B")
        else:
            lab, col = "Düşük güven", QColor(mo.RED)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(col.red(), col.green(), col.blue(), 32))
        chip_w = QFontMetrics(font(13, bold=True)).horizontalAdvance(lab) + 28
        p.drawRoundedRect(QRectF(0, 108, chip_w, 28), 14, 14)
        p.setBrush(col)
        p.drawEllipse(QPointF(14, 122), 4, 4)
        p.setFont(font(13, bold=True))
        p.setPen(col)
        p.drawText(QRectF(26, 108, chip_w - 26, 28), Qt.AlignLeft | Qt.AlignVCenter, lab)
        # halka
        mo.draw_star8(p, gx, gy, gr + 14, QColor(201, 162, 75, 22), QColor(201, 162, 75, 120), 1.2)
        ring = QRectF(gx - gr, gy - gr, 2 * gr, 2 * gr)
        p.setBrush(Qt.NoBrush)
        pen = QPen(QColor("#e8dfc8"), 13)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(ring, 0, 360 * 16)
        cg = QConicalGradient(gx, gy, 90)
        cg.setColorAt(0, mo.TURQ); cg.setColorAt(0.6, mo.COBALT_L); cg.setColorAt(1, mo.TURQ)
        pen2 = QPen(QBrush(cg), 13)
        pen2.setCapStyle(Qt.RoundCap)
        p.setPen(pen2)
        p.drawArc(ring, 90 * 16, int(-360 * 16 * max(self.shown, 0.004)))
        p.setPen(QColor(mo.COBALT))
        p.setFont(font(26, bold=True, serif=True))
        p.drawText(QRectF(gx - gr, gy - 24, 2 * gr, 34), Qt.AlignCenter, f"{self.shown*100:.0f}%")
        p.setFont(font(11))
        p.setPen(QColor("#7a705a"))
        p.drawText(QRectF(gx - gr, gy + 8, 2 * gr, 18), Qt.AlignCenter, "güven")


class RunnerUps(QWidget):
    """2. ve 3. tahmin: küçük rozet + ad + yüzde + ince çubuk."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(112)
        self.items: list[tuple[str, float]] = []

    def set_items(self, items):
        self.items = items
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        for i, (name, prob) in enumerate(self.items):
            y = 6 + i * 52
            mo.draw_star8(p, 16, y + 16, 15, mo.COBALT_L, mo.GOLD, 1.3)
            p.setFont(font(13, bold=True))
            p.setPen(Qt.white)
            p.drawText(QRectF(1, y + 1, 30, 30), Qt.AlignCenter, str(i + 2))
            p.setFont(font(17, serif=True))
            p.setPen(QColor(mo.INK))
            p.drawText(QRectF(42, y - 2, w - 130, 22), Qt.AlignLeft | Qt.AlignVCenter, name)
            p.setFont(font(15, bold=True))
            p.drawText(QRectF(w - 80, y - 2, 78, 22), Qt.AlignRight | Qt.AlignVCenter, f"{prob*100:.1f}%")
            bx, by, bw = 42.0, y + 24.0, w - 44.0
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#eadfc6"))
            p.drawRoundedRect(QRectF(bx, by, bw, 8), 4, 4)
            g = QLinearGradient(bx, 0, bx + bw, 0)
            g.setColorAt(0, QColor("#7fc9c8")); g.setColorAt(1, QColor("#8ea0d6"))
            p.setBrush(QBrush(g))
            p.drawRoundedRect(QRectF(bx, by, max(6.0, bw * prob), 8), 4, 4)


class PredictTab(QWidget):
    current_is_snapshot = False
    live_done = Signal(dict)

    def __init__(self, predictor: Predictor | None, err: str = ""):
        super().__init__()
        self.pred = predictor
        self.current: Image.Image | None = None
        self.camera = None
        self.sink = None
        self.last_frame: QImage | None = None
        self._last_paint = 0.0
        self._busy = False
        self.setAcceptDrops(True)
        self.live_done.connect(self._live_result)

        self.view = ImageView()
        self.hero = ResultHero()
        self.hero.n_classes = len(predictor.class_names) if predictor else 25
        self.runners = RunnerUps()
        self.desc = QLabel("")
        self.desc.setWordWrap(True)
        self.desc.setStyleSheet(f"color: {INK}; font-family: {SERIF}; font-size: 15px; font-style: italic;"
                                " padding: 10px 14px; background: rgba(201,162,75,0.14); border-radius: 12px;")
        self.desc.setVisible(False)
        self.status = QLabel(err or "Hazır.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #7a705a; font-size: 12px;")
        self.warn = QLabel("")
        self.warn.setStyleSheet(f"color: {RED}; font-weight: 700; font-size: 13px;")
        self.warn.setWordWrap(True)
        self.cam_chk = QCheckBox("Grad-CAM ısı haritasını göster")

        b_file = QPushButton("Dosya aç")
        b_paste = QPushButton("Panodan yapıştır")
        b_url = QPushButton("URL'den aç")
        self.b_cam = QPushButton("Kamerayı aç")
        self.b_cam.setObjectName("accent")
        self.b_snap = QPushButton("Kareyi yakala")
        self.b_snap.setObjectName("accent")
        self.b_snap.setEnabled(False)
        self.live_chk = QCheckBox("Canlı tahmin")
        self.live_chk.setEnabled(False)
        for b in (b_file, b_paste, b_url, self.b_cam, self.b_snap):
            b.setCursor(Qt.PointingHandCursor)
        b_file.clicked.connect(self.open_file)
        b_paste.clicked.connect(self.paste)
        b_url.clicked.connect(self.open_url)
        self.b_cam.clicked.connect(self.toggle_camera)
        self.b_snap.clicked.connect(self.snap)
        self.cam_chk.toggled.connect(lambda _: self.current and self.run_predict(self.current))

        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.view, 1)
        r1 = QHBoxLayout()
        r1.setSpacing(10)
        for b in (b_file, b_paste, b_url):
            r1.addWidget(b)
        left.addLayout(r1)
        r2 = QHBoxLayout()
        r2.setSpacing(10)
        r2.addWidget(self.b_cam)
        r2.addWidget(self.b_snap)
        r2.addWidget(self.live_chk)
        r2.addStretch(1)
        left.addLayout(r2)

        right = QVBoxLayout()
        right.setSpacing(10)
        right.addWidget(section_title("Tahmin", "Fotoğraftaki yemek hangisi?"))
        right.addWidget(self.hero)
        right.addWidget(self.desc)
        right.addWidget(self.runners)
        right.addWidget(self.warn)
        right.addStretch(1)
        right.addWidget(self.cam_chk)
        hint = QLabel("İpucu: internette bir görsele sağ tıkla → «Görüntüyü kopyala», sonra "
                      "«Panodan yapıştır» (Ctrl+V).")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #7a705a; font-size: 12px;")
        right.addWidget(hint)
        right.addWidget(self.status)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(22, 16, 22, 14)
        lay.setSpacing(18)
        lay.addWidget(card(left), 11)
        lay.addWidget(card(right), 9)

        self.timer = QTimer(self)
        self.timer.setInterval(700)
        self.timer.timeout.connect(self._live_tick)

    # ---- girdi yolları
    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Görüntü seç", "", "Görüntüler (*.jpg *.jpeg *.png *.bmp *.webp)")
        if path:
            self._load(path)

    def open_url(self):
        url, ok = QInputDialog.getText(self, "URL", "Görüntü adresi:")
        if ok and url.strip():
            self._load(url.strip())

    def paste(self):
        cb = QApplication.clipboard()
        md = cb.mimeData()
        if md.hasImage():
            self.set_image(qimage_to_pil(cb.image()))
        elif md.hasUrls() and md.urls():
            self._load(md.urls()[0].toString())
        elif cb.text().startswith(("http://", "https://")):
            self._load(cb.text().strip())
        else:
            self.status.setText("Panoda görüntü ya da görüntü adresi yok.")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasImage():
            e.acceptProposedAction()

    def dropEvent(self, e):
        md = e.mimeData()
        if md.hasUrls():
            u = md.urls()[0]
            self._load(u.toLocalFile() if u.isLocalFile() else u.toString())
        elif md.hasImage():
            self.set_image(qimage_to_pil(md.imageData()))

    def _load(self, src: str):
        try:
            self.set_image(load_image(src))
        except Exception as ex:  # noqa: BLE001
            self.status.setText(f"Açılamadı: {ex}")

    # ---- kamera (QtMultimedia)
    def toggle_camera(self):
        if self.camera is not None:
            self.stop_camera()
            return
        try:
            from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink
            devs = QMediaDevices.videoInputs()
            if not devs:
                self.status.setText("Kamera bulunamadı.")
                return
            self.camera = QCamera(devs[0])
            self.session = QMediaCaptureSession()
            self.sink = QVideoSink()
            self.session.setCamera(self.camera)
            self.session.setVideoSink(self.sink)
            self.sink.videoFrameChanged.connect(self._frame)
            self.camera.start()
            self.b_cam.setText("Kamerayı kapat")
            self.b_snap.setEnabled(True)
            self.live_chk.setEnabled(True)
            self.timer.start()
            self.status.setText("Kamera açık. «Kareyi yakala» ya da «Canlı tahmin».")
        except ImportError:
            self.camera = None
            self.status.setText("Kamera modülü yok. Terminalde: pip install PySide6-Addons  (sonra uygulamayı yeniden aç)")
        except Exception as ex:  # noqa: BLE001
            self.camera = None
            self.status.setText(f"Kamera açılamadı: {ex}")

    def stop_camera(self):
        self.timer.stop()
        if self.camera is not None:
            self.camera.stop()
        self.camera = None
        self.b_cam.setText("Kamerayı aç")
        self.b_snap.setEnabled(False)
        self.live_chk.setEnabled(False)
        self.live_chk.setChecked(False)

    def _frame(self, frame):
        qi = frame.toImage()
        if qi.isNull():
            return
        self.last_frame = qi
        now = time.monotonic()
        if self.camera is not None and not self.current_is_snapshot and now - self._last_paint > 0.045:
            self._last_paint = now                       # en çok ~22 kare/sn çiz
            self.view.show_live(qi.scaled(960, 960, Qt.KeepAspectRatio, Qt.FastTransformation))

    def snap(self):
        if self.last_frame is None:
            return
        self.current_is_snapshot = True
        self.set_image(qimage_to_pil(self.last_frame))
        QTimer.singleShot(2500, self._resume_preview)

    def _resume_preview(self):
        self.current_is_snapshot = False

    def _live_tick(self):
        """Canlı tahmin arka plan iş parçacığında koşar; arayüz donmaz, meşgulken kare atlanır."""
        if self._busy or not (self.live_chk.isChecked() and self.last_frame is not None
                              and self.camera is not None and self.pred is not None):
            return
        small = self.last_frame.scaled(640, 640, Qt.KeepAspectRatio, Qt.FastTransformation)
        img = qimage_to_pil(small)
        self.current = img
        self._busy = True

        def work():
            try:
                a = self.pred.analyze(img, 3)
            except Exception as ex:  # noqa: BLE001
                a = {"error": str(ex)}
            self.live_done.emit(a)
        threading.Thread(target=work, daemon=True).start()

    def _live_result(self, a: dict):
        self._busy = False
        if "error" in a:
            self.status.setText(f"Canlı tahmin hatası: {a['error']}")
            return
        self.show_analysis(a)

    # ---- tahmin
    def set_image(self, img: Image.Image):
        self.current = img
        self.run_predict(img)

    def run_predict(self, img: Image.Image, show: bool = True):
        if self.pred is None:
            self.status.setText("Model yüklü değil. Önce eğitim: python -m src.train --run <ad>")
            return
        a = self.pred.analyze(img, 3)
        self.show_analysis(a)
        shown = self.pred.gradcam(img) if (self.cam_chk.isChecked() and a["known"]) else img
        if show or self.cam_chk.isChecked():
            self.view.show_pil(shown)
        self.status.setText(f"Model: {self.pred.model_name} · koşu: {self.pred.run}")

    def show_analysis(self, a: dict):
        res = a["top"]
        name, prob = res[0]
        if a["known"]:
            self.hero.set_result(name, prob)
            self.runners.set_items(res[1:])
            info = DISH_INFO.get(name, "")
            self.desc.setText(info)
            self.desc.setVisible(bool(info))
            self.warn.setText("Model bu tahminden pek emin değil; fotoğrafı yakınlaştırmayı deneyin."
                              if prob < 0.5 else "")
        else:
            self.hero.set_unknown(name, prob)
            self.runners.set_items([])
            self.desc.setText(f"Bu görüntü eğitimde gördüğüm {len(self.pred.class_names)} Türk yemeğinden birine yeterince benzemiyor. "
                              "Yemek listemde yoksa ya da fotoğraf net değilse bu beklenen bir sonuçtur.")
            self.desc.setVisible(True)
            self.warn.setText("")


# ------------------------------------------------------------------ Model nasıl çalışıyor
class HowTab(QWidget):
    """Yöntemi baştan sona, sade Türkçe ile anlatan sayfa."""

    ARCH = {
        "simple_cnn": "Kendi yazdığımız sade CNN: 5 blok, her blokta iki 3×3 evrişim + BatchNorm + ReLU, blok sonunda 2×2 maksimum havuzlama; kanallar 32→64→128→256→256. Hazır ağırlık yok, her şey sıfırdan eğitildi.",
        "resnet18": "18 katmanlı artık (residual) ağ: 3×3 evrişimler, BatchNorm, ReLU ve katmanları atlayan kısa yollar.",
        "resnet50": "50 katmanlı artık ağ; bottleneck bloklar (1×1 → 3×3 → 1×1 evrişim) ile daha derin ama verimli.",
        "efficientnet_b0": "MBConv blokları, derinlemesine ayrılabilir evrişim ve squeeze-excitation dikkati; derinlik, genişlik ve çözünürlük birlikte ölçeklenir.",
        "efficientnet_v2_s": "EfficientNetV2: erken katmanlarda Fused-MBConv, sonrasında MBConv; daha hızlı eğitim ve daha yüksek ImageNet doğruluğu.",
        "mobilenet_v3_large": "Ters artık bloklar + derinlemesine ayrılabilir evrişim; telefon ve gömülü cihazlar için hafif CNN.",
        "convnext_tiny": "Modernleştirilmiş saf CNN: 7×7 derinlemesine evrişim, LayerNorm, GELU, ters bottleneck; ViT dönemi tasarım ilkeleriyle yeniden kurulmuş bir evrişim ağı.",
    }

    def __init__(self, predictor: Predictor | None):
        super().__init__()
        n_cls = len(predictor.class_names) if predictor else 25
        data_line = ("<b>1 · Veri:</b> TurkishFoods-25, 25 yemek, ~11,5 bin görüntü (Kayıkçı, Başol, Dörter, UBMK 2019).<br>"
                     if n_cls == 25 else
                     f"<b>1 · Veri:</b> TurkishFoods-25 (Kayıkçı, Başol, Dörter, UBMK 2019) + {n_cls - 25} genişletme sınıfı "
                     "(Hugging Face alpsahin/Turkish-Food-Dataset-v3; boyut ve JPEG kalitesi orijinale eşlendi).<br>")
        name = predictor.model_name if predictor else "resnet18"
        npar = sum(q.numel() for q in predictor.model.parameters()) if predictor else 0
        size = predictor.img_size if predictor else 224
        arch = self.ARCH.get(name, "Evrişim katmanlarından oluşan görüntü sınıflandırıcı.")

        def para(html: str) -> QLabel:
            lb = QLabel(html)
            lb.setWordWrap(True)
            lb.setTextFormat(Qt.RichText)
            lb.setStyleSheet(f"color: #2c3b44; font-size: 14px; line-height: 150%;")
            lb.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            return lb

        def block(title: str, sub: str, *paras: str) -> QWidget:
            lay = QVBoxLayout()
            lay.setSpacing(8)
            lay.addWidget(W.card_title(title, sub))
            for t in paras:
                lay.addWidget(para(t))
            lay.addStretch(1)
            return W.make_card(lay)

        body = QVBoxLayout()
        body.setSpacing(16)
        body.setContentsMargins(24, 12, 24, 20)

        # 1) akış
        lay = QVBoxLayout()
        lay.addWidget(W.card_title("Bir fotoğraf nasıl yemeğin adına dönüşür?", "Altı durak; kırmızı olanlar öğrenilen ve karar veren kısımlar"))
        lay.addWidget(W.FlowDiagram())
        body.addWidget(W.make_card(lay))

        # 2) CNN
        lay = QVBoxLayout()
        lay.setSpacing(8)
        lay.addWidget(W.card_title("İçeride ne oluyor? Evet, bu bir CNN", f"Aktif omurga: {name} · {size}×{size} giriş" + (f" · {npar/1e6:.1f} milyon parametre" if npar else "")))
        lay.addWidget(para(
            "<b>CNN (evrişimli sinir ağı)</b>, fotoğrafı küçük pencerelerle (ör. 3×3 piksellik <i>filtre</i>) tarar. "
            "Her filtre belirli bir örüntüyü arar; aynı filtre görüntünün her yerinde kullanılır. "
            "Katman katman ilerledikçe görüntü küçülür, ama her noktada tutulan bilgi zenginleşir: "
            "önce kenar ve renk, sonra doku, sonra parçalar, en sonunda «bu bir pilav tabağı» gibi bütün anlam."))
        lay.addWidget(W.CnnStages())
        lay.addWidget(para(
            f"<b>{name}</b>: {arch} Son katmanda özellikler tek bir vektöre özetlenir (global ortalama havuzlama) ve "
            f"{n_cls} çıkışlı doğrusal bir katman her yemek için bir <i>ham puan</i> (logit) üretir. "
            "Tam bağlı klasik bir yapay sinir ağından farkı: filtreler ağırlık paylaşır, bu yüzden görüntülerde çok daha az parametreyle çok daha iyi çalışır. "
            "<span style='color:#74808A'>(Şemadaki boyutlar resnet18 @224 örneğidir; diğer omurgalarda sayılar değişir, mantık aynıdır.)</span>"))
        body.addWidget(W.make_card(lay))

        # 3) iki sütun
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(block(
            ("Neden sade CNN? (sıfırdan)" if name == "simple_cnn" else "Neden hazır omurga? (transfer öğrenme)"),
            ("Her ağırlık bu veriden öğrenildi" if name == "simple_cnn" else "Az veriyle büyük başarı"),
            ("Ağı kendimiz kurduk: katmanlar, filtre sayıları ve eğitim döngüsü bize ait; yalnızca PyTorch kütüphanesini kullandık. "
             "Önceden eğitilmiş ağırlık yok; başlangıç rastgele (Kaiming)." if name == "simple_cnn" else
             "Elimizde yaklaşık 9 bin eğitim fotoğrafı var; bir CNN'i sıfırdan eğitmek için az. "
             "Bu yüzden ImageNet'te 1,2 milyon fotoğrafla önceden eğitilmiş bir ağdan başlıyoruz: kenar, doku, renk bilgisi hazır."),
            (f"Küçük bir ağ ({n_cls} sınıf) az veriyle aşırı öğrenmeye yatkındır; bunu veri artırma, Dropout, BatchNorm, ağırlık sönümü ve erken durdurma ile sınırlıyoruz. "
             "Hazır omurgalı modellerle farkı Sonuçlar sekmesindeki karşılaştırmalardan okunabilir." if name == "simple_cnn" else
             f"Yalnızca son katman {n_cls} yemeğe göre yeniden kuruluyor; sonra tüm ağ küçük adımlarla <b>ince ayar</b> yapılıyor. "
             "Bunun faydası varsayım değil: <i>--no-pretrained</i> ablasyonuyla sıfırdan eğitimle karşılaştırılıp ölçülecek.")), 1)
        row.addWidget(block(
            "Nasıl eğitildi?", "Her adım kayıt altında",
            data_line +
            "<b>2 · Kopya temizliği:</b> aynı fotoğraf hem eğitimde hem testte olursa başarı yapay şişer. Birebir (MD5) ve neredeyse aynı (dHash) kopyalar test ve doğrulamadan atıldı.<br>"
            "<b>3 · Artırma:</b> rastgele kırpma, çevirme, ±15° döndürme, renk oynatma.<br>" +
            ("<b>4 · Tek aşama:</b> tüm ağ baştan eğitilir (AdamW, kosinüs öğrenme hızı). Kayıp: sınıf ağırlıklı çapraz entropi + etiket yumuşatma 0,1.<br>"
             if name == "simple_cnn" else
             "<b>4 · İki aşama:</b> önce yalnız kafa, sonra tüm ağ. Kayıp: sınıf ağırlıklı çapraz entropi + etiket yumuşatma 0,1.<br>") +
            "<b>5 · Seçim:</b> en iyi epoch, doğrulama makro-F1'ine göre; test kümesine yalnızca bir kez bakılır."), 1)
        body.addLayout(row)

        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(block(
            "Nasıl ölçüldü?", "Doğruluk tek başına yetmez",
            "<b>Doğruluk</b> doğru bilinenlerin oranı. <b>Precision</b>: «Mantı» dediğimin kaçı gerçekten mantı. <b>Recall</b>: gerçek mantıların kaçını yakaladım. "
            "<b>F1</b> bu ikisinin dengesi; <b>makro-F1</b> sınıfları eşit sayar, bu yüzden dengesiz veride doğruluktan daha dürüsttür.",
            "<b>MCC</b> şansı düzelten tek sayı (1 mükemmel, 0 rastgele). <b>Top-3</b>: doğru yemek ilk üç tahminde mi. "
            "<b>ECE</b>: modelin söylediği güven gerçek başarıyla uyuşuyor mu (düşük iyi). "
            "<b>%95 güven aralığı</b>: test kümesi 1000 kez yeniden örneklenerek hesaplanan belirsizlik; <b>McNemar</b> iki modelin farkı şans mı sorusunu yanıtlar."), 1)
        row.addWidget(block(
            "«Tanımıyorum» nasıl karar verir?", "Softmax her zaman bir ad seçer",
            f"Model tabağa baksa da çiçeğe baksa da {n_cls} olasılık üretir ve toplamları 1 olur. Bu yüzden ayrıca bir <b>«bu yemeklerden biri mi?» skoru</b> hesaplanır: "
            "ham puanların <i>enerjisi</i> (logsumexp). Gerçek yemeklerde yüksek, bilmediği görüntülerde düşük olma eğilimindedir.",
            "<b>Eşik</b> yalnızca doğrulama yemek fotoğraflarından seçilir (%90'ı kabul edilsin). Başarı CIFAR-10, Tiny-ImageNet, çiçek ve listede olmayan yemeklerle (Food-101) ölçülür; sonuçlar Sonuçlar sekmesinde. "
            "Dürüst not: ayrım var ama kusursuz değil, bazı yemek-dışı görüntüler kabul edilir."), 1)
        body.addLayout(row)

        body.addWidget(block(
            "Sınırlar ve dürüst notlar", "Rapora aynen yazılabilir",
            "<b>Veri web kaynaklı:</b> test başarısı gerçek telefon fotoğraflarında daha düşük olabilir; bunu canlı testte kendin görürsün. "
            "<b>Önizleme modeli:</b> şu an yüklü model küçük bir ön deneme; asıl modeller Optuna ile seçilip daha güçlü omurgalarla eğitilecek. "
            "<b>Çok yemekli tabaklar</b> ve listede olmayan yemekler eğitim dağılımının dışındadır. "
            "<b>Reddetme eşiği</b> bir ödünleşimdir: daha çok reddedersek gerçek yemekleri de daha çok kaçırırız."))
        body.addStretch(1)

        holder = QWidget()
        holder.setLayout(body)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        scroll.setFrameShape(QFrame.NoFrame)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)


class ResultsTab(QWidget):
    """Test sonuçları: göstergeler, sınıf başına çubuklar, karışıklık matrisi, «Tanımıyorum» ölçümü."""

    def __init__(self, run: str | None):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        holder = QWidget()
        self.lay = QVBoxLayout(holder)
        self.lay.setContentsMargins(24, 12, 24, 20)
        self.lay.setSpacing(16)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(holder)
        outer.addWidget(scroll)
        self.build(run)

    def build(self, run):
        f = ARTIFACTS / (run or "") / "metrics.json"
        if not run or not f.exists():
            inner = QVBoxLayout()
            inner.addWidget(W.card_title("Henüz sonuç yok", "Önce eğitim: python -m src.train --run <ad>"))
            self.lay.addWidget(W.make_card(inner))
            return
        m = json.loads(f.read_text(encoding="utf-8"))
        t, ci, d = m["test"], m["test_ci"], m["dedup"]
        head = QLabel(f"Koşu <b>{m['run']}</b> · {m['cfg']['model']} · {m['cfg']['img_size']} px · en iyi epoch {m['best_epoch']} · "
                      f"test {m['n_test']} görüntü (kopya temizliği {d['test']['raw']} → {d['test']['kept']})")
        head.setStyleSheet(f"color: {W.MUTED}; font-size: 13px;")
        self.lay.addWidget(head)

        tiles = QHBoxLayout()
        tiles.setSpacing(16)
        tiles.addWidget(W.StatCard("Doğruluk", t["accuracy"], f"%95 GA {ci['accuracy_ci'][0]:.3f} – {ci['accuracy_ci'][1]:.3f}", W.TEAL))
        tiles.addWidget(W.StatCard("Makro-F1", t["macro_f1"], f"%95 GA {ci['macro_f1_ci'][0]:.3f} – {ci['macro_f1_ci'][1]:.3f}", W.RED))
        tiles.addWidget(W.StatCard("MCC", t["mcc"], "çok sınıflı Matthews", W.TEAL))
        tiles.addWidget(W.StatCard("Top-3", t["top3_accuracy"], f"ECE {t['ece']:.3f} (düşük iyi)", W.RED))
        self.lay.addLayout(tiles)

        row = QHBoxLayout()
        row.setSpacing(16)
        left = QVBoxLayout()
        left.addWidget(W.card_title("Sınıf başına başarı", "F1 çubuğu · P = precision, R = recall · en zayıftan en iyiye"))
        left.addWidget(W.ClassBars(t["per_class"]))
        left.addStretch(1)
        row.addWidget(W.make_card(left), 5)

        right = QVBoxLayout()
        right.addWidget(W.card_title("Karışıklık matrisi", "Satır: gerçek yemek · sütun: tahmin · turkuaz doğru, kırmızı hata (üstüne gel)"))
        npz = ARTIFACTS / run / "test_preds.npz"
        if npz.exists():
            z = np.load(npz)
            from src.config import ALL_CLASS_NAMES as CLASS_NAMES
            CLASS_NAMES = CLASS_NAMES[: z["probs"].shape[1]]
            cv = W.ConfusionView(z["y"], z["probs"], CLASS_NAMES)
            cv.setMinimumHeight(560)
            right.addWidget(cv, 1)
            tops = cv.top_confusions(4)
            if tops:
                txt = "  ·  ".join(f"<b>{CLASS_NAMES[r]}</b> → {CLASS_NAMES[c]} ({n})" for n, r, c in tops)
                lb = QLabel(f"En sık karışanlar (gerçek → tahmin): {txt}")
                lb.setWordWrap(True)
                lb.setStyleSheet(f"color: {W.MUTED}; font-size: 12px;")
                right.addWidget(lb)
        else:
            right.addWidget(QLabel("test_preds.npz yok"))
        row.addWidget(W.make_card(right), 6)
        self.lay.addLayout(row)

        of = ARTIFACTS / run / "ood.json"
        if of.exists():
            o = json.loads(of.read_text(encoding="utf-8"))
            tr = o["tradeoff"][f"{o['retention_target']:.2f}"]
            names = {"cifar10": "CIFAR-10 (nesneler)", "tiny-imagenet": "Tiny-ImageNet", "flowers": "Çiçekler", "food101": "Listede olmayan yemek*"}
            auc = o["per_set"]["_mean_auroc"][o["method"]]
            box = QHBoxLayout()
            box.setSpacing(24)
            l2 = QVBoxLayout()
            l2.addWidget(W.card_title("«Tanımıyorum» ölçümü", f"skor: {o['method']} · eşik: doğrulama yemeklerinin %{o['retention_target']*100:.0f}'ı kabul"))
            l2.addWidget(W.RejectBars({names[k]: v for k, v in tr["ood_rejected"].items()}, tr["id_test_false_reject"]))
            box.addLayout(l2, 3)
            r2 = QVBoxLayout()
            r2.addSpacing(8)
            k = QLabel(f"<span style='font-size:12px;color:{W.MUTED}'>ORTALAMA AUROC</span><br>"
                       f"<span style=\"font-family:'DM Serif Display';font-size:40px;color:{W.INK}\">{auc:.2f}</span><br>"
                       f"<span style='font-size:12px;color:{W.MUTED}'>1,00 kusursuz ayrım · 0,50 rastgele<br>*en zor küme: yemek ama listede yok<br>"
                       f"eşik yalnız doğrulama yemeklerinden; OOD sonuçları ayrı tutulan yarıdan</span>")
            k.setWordWrap(True)
            r2.addWidget(k)
            r2.addStretch(1)
            box.addLayout(r2, 2)
            self.lay.addWidget(W.make_card(box))
        self.lay.addStretch(1)



# ------------------------------------------------------------------ Sonuçlar
class LogTab(QWidget):
    def __init__(self):
        super().__init__()
        self.decisions = QTextBrowser()
        self.exp = QTableWidget(0, 0)
        self.exp.verticalHeader().setVisible(False)
        self.exp.setAlternatingRowColors(True)
        self.exp.setEditTriggers(QTableWidget.NoEditTriggers)
        self.note = QLineEdit()
        self.note.setPlaceholderText("Geliştirme notu yazın (dev_log.md'ye eklenir)…")
        btn = QPushButton("Not ekle")
        btn.setObjectName("accent")
        btn.clicked.connect(self.add_note)
        row = QHBoxLayout()
        row.addWidget(self.note, 1)
        row.addWidget(btn)
        inner = QVBoxLayout()
        inner.setSpacing(8)
        inner.addWidget(section_title("Kayıt günlüğü", "Rapor yazarken kullanılacak karar ve deney kayıtları"))
        inner.addWidget(QLabel("<b>Karar günlüğü</b>  (logs/decisions.md)"))
        inner.addWidget(self.decisions, 3)
        inner.addWidget(QLabel("<b>Deney günlüğü</b>  (logs/experiments.csv)"))
        inner.addWidget(self.exp, 2)
        inner.addLayout(row)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 16, 22, 14)
        lay.addWidget(card(inner))
        self.refresh()

    def refresh(self):
        f = LOGS / "decisions.md"
        self.decisions.setMarkdown(f.read_text(encoding="utf-8") if f.exists() else "_Henüz kayıt yok._")
        e = LOGS / "experiments.csv"
        if e.exists():
            rows = list(csv.reader(open(e, encoding="utf-8")))
            if rows:
                self.exp.setColumnCount(len(rows[0]))
                self.exp.setHorizontalHeaderLabels(rows[0])
                self.exp.setRowCount(len(rows) - 1)
                for i, r in enumerate(rows[1:]):
                    for j, v in enumerate(r):
                        self.exp.setItem(i, j, QTableWidgetItem(v))

    def add_note(self):
        t = self.note.text().strip()
        if t:
            log_note(t)
            self.note.clear()
            QMessageBox.information(self, "Kaydedildi", "Not logs/dev_log.md dosyasına eklendi.")


class MainWindow(QMainWindow):
    PAGES = [("Fotoğraftan yemek tanı", "Bir fotoğraf bırak, yemeğin adını söylesin"),
             ("Model nasıl çalışıyor", "Fotoğraftan karara, adım adım"),
             ("Sonuçlar", "Test kümesinde ölçülen başarı ve hatalar"),
             ("Kayıt günlüğü", "Rapor için karar ve deney kayıtları")]

    def __init__(self, run: str | None = None):
        super().__init__()
        self.setWindowTitle("Türk Mutfağı Tanıma")
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Window)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.resize(1240, 820)
        self.setMinimumSize(1020, 680)
        predictor, err = None, ""
        try:
            predictor = Predictor(run)
        except Exception as ex:  # noqa: BLE001
            err = str(ex)
        self.predict_tab = PredictTab(predictor, err)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.predict_tab)
        self.stack.addWidget(HowTab(predictor))
        self.stack.addWidget(ResultsTab(predictor.run if predictor else run))
        self.stack.addWidget(LogTab())

        self.banner = W.Sidebar(self)          # (eski ad: banner) gezinme
        self.banner.navigate.connect(self.goto)
        self.banner.set_info(predictor.model_name if predictor else "model yok",
                             predictor.run if predictor else "önce eğitim")
        self.top = W.TopBar(self)
        self.status = W.StatusBar()
        ncl = len(predictor.class_names) if predictor else 25
        self.status.set_text("Veri: TurkishFoods-25 (Kayıkçı, Başol, Dörter, UBMK 2019)" if ncl == 25 else
                             f"Veri: TurkishFoods-25 + {ncl - 25} sınıf (alpsahin v3) · {ncl} yemek")

        shell = W.Shell(self)
        row = QHBoxLayout(shell)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.banner)
        right = QVBoxLayout()
        right.setSpacing(0)
        right.addWidget(self.top)
        right.addWidget(self.stack, 1)
        right.addWidget(self.status)
        row.addLayout(right, 1)
        self.setCentralWidget(shell)
        self.goto(0)

        act = QAction("Yapıştır", self)
        act.setShortcut(QKeySequence.Paste)
        act.triggered.connect(self.predict_tab.paste)
        self.addAction(act)

    def goto(self, k: int):
        self.stack.setCurrentIndex(k)
        self.banner.set_current(k)
        self.top.set_title(*self.PAGES[k])

    def closeEvent(self, e):
        self.predict_tab.stop_camera()
        super().closeEvent(e)



def setup_app(app: QApplication) -> None:
    """Gömülü yazı tipleri, uygulama yazısı, stil ve logo simgesi."""
    from PySide6.QtGui import QFontDatabase, QIcon
    fdir = Path(__file__).resolve().parent / "fonts"
    for f in fdir.glob("*.ttf"):
        QFontDatabase.addApplicationFont(str(f))
    base = QFont(SANS)
    base.setPixelSize(14)
    app.setFont(base)
    app.setStyleSheet(QSS)
    logo = Path(__file__).resolve().parent / "assets" / "logo.png"
    if not logo.exists():
        logo.parent.mkdir(exist_ok=True)
        mo.render_logo_png(str(logo), 512)
    app.setWindowIcon(QIcon(str(logo)))
    app.setApplicationName("Türk Mutfağı Tanıma")


def main():
    run = None
    if "--run" in sys.argv:
        run = sys.argv[sys.argv.index("--run") + 1]
    app = QApplication(sys.argv)
    setup_app(app)
    w = MainWindow(run)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
