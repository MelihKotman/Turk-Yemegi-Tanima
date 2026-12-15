"""Modern + Türk esintili arayüz parçaları: yan menü, üst çubuk, kartlar, grafikler, akış diyagramları."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QGraphicsDropShadowEffect, QHBoxLayout, QLabel, QMainWindow, QPushButton,
                               QSizeGrip, QSizePolicy, QToolTip, QVBoxLayout, QWidget)

from app import motifs as mo

TEAL, TEAL_D, RED, INK, MUTED, PAPER = "#0E9996", "#0A6F71", "#D7192D", "#16303A", "#74808A", "#F5F1E8"
RADIUS = 18
CONF_SHORT = {"Hünkâr Beğendi": "Hünkâr B.", "Biber Dolması": "Biber D.", "Pirinç Pilavı": "Pirinç P.",
              "Yaprak Sarma": "Yaprak S.", "Taze Fasulye": "Taze F.", "Kuru Fasulye": "Kuru F."}


def font(px: int, bold=False, italic=False, serif=False) -> QFont:
    f = QFont("DM Serif Display") if serif else QFont("Lato")
    f.setPixelSize(px)
    f.setBold(bold and not serif)
    f.setItalic(italic)
    return f


def soft_shadow(w: QWidget, blur: int = 28, dy: int = 6, alpha: int = 34):
    ef = QGraphicsDropShadowEffect(w)
    ef.setBlurRadius(blur)
    ef.setOffset(0, dy)
    ef.setColor(QColor(30, 40, 50, alpha))
    w.setGraphicsEffect(ef)


# ------------------------------------------------------------------ kabuk
class Sidebar(QWidget):
    """Sol menü: turkuaz zemin, logo, 4 sekme, model bilgisi. Çini yıldızı ile işaretlenmiş."""
    navigate = Signal(int)
    ITEMS = [("Tanı", "Fotoğraftan yemek tanı"), ("Model nasıl çalışıyor", "Yöntem adım adım"),
             ("Sonuçlar", "Ölçümler ve hatalar"), ("Günlük", "Karar ve deney kaydı")]

    def __init__(self, window: QMainWindow):
        super().__init__()
        self.win = window
        self.setFixedWidth(240)
        self.cur, self.hover = 0, -1
        self.info = ("", "")
        self.setMouseTracking(True)

    def set_current(self, k: int, emit: bool = False):
        self.cur = k
        self.update()
        if emit:
            self.navigate.emit(k)

    def set_info(self, a: str, b: str):
        self.info = (a, b)
        self.update()

    def _item_rect(self, i: int) -> QRectF:
        return QRectF(14, 156 + i * 58, self.width() - 28, 50)

    def mouseMoveEvent(self, e):
        h = next((i for i in range(len(self.ITEMS)) if self._item_rect(i).contains(e.position())), -1)
        if h != self.hover:
            self.hover = h
            self.setCursor(Qt.PointingHandCursor if h >= 0 else Qt.ArrowCursor)
            self.update()

    def leaveEvent(self, _):
        self.hover = -1
        self.update()

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        for i in range(len(self.ITEMS)):
            if self._item_rect(i).contains(e.position()):
                self.set_current(i, emit=True)
                return
        if self.win.windowHandle():
            self.win.windowHandle().startSystemMove()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        r = 0 if self.win.isMaximized() else RADIUS
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w + r, h), r, r)
        p.setClipPath(clip)
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, QColor("#10A5A1"))
        g.setColorAt(1, QColor("#075E61"))
        p.fillRect(self.rect(), g)
        # alt köşede büyük, soluk Selçuklu yıldızları
        mo.draw_star8(p, w * 0.62, h - 120, 150, QColor(255, 255, 255, 14), QColor(255, 255, 255, 40), 1.4)
        mo.draw_star8(p, w * 0.62, h - 120, 104, QColor(0, 0, 0, 0), QColor(255, 255, 255, 34), 1.2)
        mo.draw_star8(p, w * 0.62, h - 120, 56, QColor(215, 25, 45, 60))
        # logo + ad
        mo.draw_logo(p, 54, 62, 32)
        p.setFont(font(22, serif=True))
        p.setPen(QColor("#FFFDF6"))
        p.drawText(QRectF(96, 36, w - 100, 28), Qt.AlignLeft | Qt.AlignVCenter, "Türk Mutfağı")
        p.drawText(QRectF(96, 60, w - 100, 28), Qt.AlignLeft | Qt.AlignVCenter, "Tanıma")
        # ince ayraç
        p.setPen(QPen(QColor(255, 255, 255, 60), 1))
        p.drawLine(QPointF(20, 116), QPointF(w - 20, 116))
        p.setFont(font(11, bold=True))
        f = p.font(); f.setLetterSpacing(QFont.AbsoluteSpacing, 2); p.setFont(f)
        p.setPen(QColor(255, 255, 255, 150))
        p.drawText(QRectF(24, 126, w - 40, 20), Qt.AlignLeft | Qt.AlignVCenter, "MENÜ")
        for i, (name, sub) in enumerate(self.ITEMS):
            rc = self._item_rect(i)
            active = i == self.cur
            if active:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#FFFDF6"))
                p.drawRoundedRect(rc, 14, 14)
            elif i == self.hover:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(255, 255, 255, 30))
                p.drawRoundedRect(rc, 14, 14)
            mo.draw_star8(p, rc.left() + 26, rc.center().y(), 11,
                          QColor(RED) if active else QColor(255, 255, 255, 170))
            p.setFont(font(15, bold=True))
            p.setPen(QColor(INK) if active else QColor("#F1FFFD"))
            p.drawText(QRectF(rc.left() + 46, rc.top() + 5, rc.width() - 52, 22), Qt.AlignLeft | Qt.AlignVCenter, name)
            p.setFont(font(11))
            p.setPen(QColor(MUTED) if active else QColor(255, 255, 255, 150))
            p.drawText(QRectF(rc.left() + 46, rc.top() + 26, rc.width() - 52, 18), Qt.AlignLeft | Qt.AlignVCenter, sub)
        # model bilgisi
        box = QRectF(16, h - 78, w - 32, 56)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 46))
        p.drawRoundedRect(box, 12, 12)
        p.setFont(font(10, bold=True))
        p.setPen(QColor(255, 255, 255, 150))
        p.drawText(QRectF(box.left() + 12, box.top() + 6, box.width() - 20, 16), Qt.AlignLeft | Qt.AlignVCenter, "AKTİF MODEL")
        p.setFont(font(13, bold=True))
        p.setPen(QColor("#FFFDF6"))
        fm = QFontMetrics(p.font())
        p.drawText(QRectF(box.left() + 12, box.top() + 22, box.width() - 20, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(self.info[0], Qt.ElideRight, int(box.width() - 24)))
        p.setFont(font(11))
        p.setPen(QColor(255, 255, 255, 170))
        fm = QFontMetrics(p.font())
        p.drawText(QRectF(box.left() + 12, box.top() + 38, box.width() - 20, 16), Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(self.info[1], Qt.ElideRight, int(box.width() - 24)))


class TopBar(QWidget):
    """Sayfa başlığı + pencere düğmeleri + ince kilim şeridi. Sürükleme alanı."""

    def __init__(self, window: QMainWindow):
        super().__init__()
        self.win = window
        self.setFixedHeight(84)
        self.title, self.sub = "", ""
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 14, 18, 0)
        row.addStretch(1)
        col = QVBoxLayout()
        col.setSpacing(8)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        for txt, bg, hov, fg, fn in (("–", "#E9E4D8", "#DCD5C4", INK, window.showMinimized),
                                     ("▢", "#E9E4D8", "#DCD5C4", INK, self.toggle_max),
                                     ("✕", "#E9E4D8", RED, INK, window.close)):
            b = QPushButton(txt)
            b.setFixedSize(30, 30)
            b.setCursor(Qt.PointingHandCursor)
            hover_fg = "white" if txt == "✕" else fg
            b.setStyleSheet(f"QPushButton {{ background: {bg}; color: {fg}; border: none; border-radius: 15px; "
                            f"padding: 0; font-size: 13px; font-weight: 800; }}"
                            f"QPushButton:hover {{ background: {hov}; color: {hover_fg}; }}")
            b.clicked.connect(fn)
            btns.addWidget(b)
        col.addLayout(btns)
        col.addStretch(1)
        row.addLayout(col)

    def set_title(self, t: str, s: str):
        self.title, self.sub = t, s
        self.update()

    def toggle_max(self):
        self.win.showNormal() if self.win.isMaximized() else self.win.showMaximized()
        self.win.centralWidget().update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.win.windowHandle():
            self.win.windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, e):
        self.toggle_max()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.setFont(font(32, serif=True))
        p.setPen(QColor(INK))
        p.drawText(QRectF(28, 8, w - 220, 44), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        p.setFont(font(13))
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(30, 50, w - 220, 20), Qt.AlignLeft | Qt.AlignVCenter, self.sub)
        mo.kilim_band(p, QRectF(0, h - 10, w, 10))


class Shell(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = 0 if self.win.isMaximized() else RADIUS
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), r, r)
        p.setClipPath(path)
        p.fillRect(self.rect(), QColor(PAPER))
        p.setClipping(False)
        p.setPen(QPen(QColor(0, 0, 0, 50), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), r, r)


class StatusBar(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(24)
        row = QHBoxLayout(self)
        row.setContentsMargins(26, 0, 4, 2)
        self.lbl = QLabel("")
        self.lbl.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        row.addWidget(self.lbl, 1)
        row.addWidget(QSizeGrip(self), 0, Qt.AlignBottom | Qt.AlignRight)

    def set_text(self, t: str):
        self.lbl.setText(t)


# ------------------------------------------------------------------ sonuç bileşenleri
class StatCard(QWidget):
    """Gösterge kartı: etiket, büyük değer, ilerleme çubuğu, alt not."""

    def __init__(self, label: str, value: float, sub: str, accent: str = TEAL, fmt: str = "{:.3f}"):
        super().__init__()
        self.label, self.value, self.sub, self.accent, self.fmt = label, value, sub, accent, fmt
        self.setFixedHeight(128)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        soft_shadow(self)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(r, 20, 20)
        p.setClipPath(path)
        p.fillRect(r, QColor("white"))
        c = QColor(self.accent)
        mo.draw_star8(p, r.right() - 36, r.top() + 40, 26, QColor(c.red(), c.green(), c.blue(), 30))
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawRect(QRectF(r.left(), r.top() + 24, 4, 24))
        p.setFont(font(11, bold=True))
        f = p.font(); f.setLetterSpacing(QFont.AbsoluteSpacing, 1.6); p.setFont(f)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(r.left() + 20, r.top() + 14, r.width() - 24, 18), Qt.AlignLeft | Qt.AlignVCenter, self.label.upper())
        p.setFont(font(40, serif=True))
        p.setPen(QColor(INK))
        p.drawText(QRectF(r.left() + 20, r.top() + 32, r.width() - 24, 52), Qt.AlignLeft | Qt.AlignVCenter, self.fmt.format(self.value))
        bar = QRectF(r.left() + 20, r.top() + 88, r.width() - 40, 6)
        p.setBrush(QColor("#ECE7DB"))
        p.drawRoundedRect(bar, 3, 3)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * max(0, min(1, self.value)), 6), 3, 3)
        p.setFont(font(11))
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(r.left() + 20, r.top() + 98, r.width() - 24, 22), Qt.AlignLeft | Qt.AlignVCenter, self.sub)


def f1_color(v: float) -> QColor:
    if v >= 0.85:
        return QColor(TEAL)
    if v >= 0.75:
        return QColor("#E2A93B")
    return QColor(RED)


class ClassBars(QWidget):
    """Sınıf başına F1 çubukları (en zayıftan en iyiye) + precision/recall."""
    ROW = 30

    def __init__(self, per_class: dict):
        super().__init__()
        self.rows = sorted(per_class.items(), key=lambda kv: kv[1]["f1"])
        self.setFixedHeight(len(self.rows) * self.ROW + 34)
        self.setMinimumWidth(360)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        name_w, num_w = 104, 100
        bx, bw = name_w + 8, w - name_w - num_w - 20
        p.setFont(font(10, bold=True))
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(bx, 0, bw, 20), Qt.AlignLeft | Qt.AlignVCenter, "F1 SKORU")
        p.drawText(QRectF(w - num_w, 0, num_w, 20), Qt.AlignCenter, "P  ·  R")
        for i, (name, v) in enumerate(self.rows):
            y = 26 + i * self.ROW
            p.setFont(font(13))
            p.setPen(QColor(INK))
            p.drawText(QRectF(0, y, name_w, self.ROW - 6), Qt.AlignLeft | Qt.AlignVCenter, name)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#ECE7DB"))
            p.drawRoundedRect(QRectF(bx, y + 6, bw, 12), 6, 6)
            c = f1_color(v["f1"])
            p.setBrush(c)
            p.drawRoundedRect(QRectF(bx, y + 6, max(10, bw * v["f1"]), 12), 6, 6)
            p.setFont(font(11, bold=True))
            p.setPen(QColor("white"))
            p.drawText(QRectF(bx + 4, y + 6, max(40, bw * v["f1"]) - 8, 12), Qt.AlignRight | Qt.AlignVCenter, f"{v['f1']:.2f}")
            p.setFont(font(11))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(w - num_w, y, num_w, self.ROW - 6), Qt.AlignCenter, f"{v['precision']:.2f}  ·  {v['recall']:.2f}")


class ConfusionView(QWidget):
    """Karışıklık matrisi: doğru = turkuaz, hata = kırmızı; üstüne gelince ayrıntı."""

    def __init__(self, y: np.ndarray, probs: np.ndarray, names: list[str]):
        super().__init__()
        n = len(names)
        pred = probs.argmax(1)
        self.cm = np.zeros((n, n), int)
        for a, b in zip(y, pred):
            self.cm[a, b] += 1
        self.names = names
        self.setMouseTracking(True)
        self.setMinimumSize(420, 420)
        self.sel = None

    def _geom(self):
        n = len(self.names)
        left, top = 92, 74
        cell = min((self.width() - left - 8) / n, (self.height() - top - 8) / n)
        return n, left, top, cell

    def mouseMoveEvent(self, e):
        n, left, top, cell = self._geom()
        c = int((e.position().x() - left) // cell)
        r = int((e.position().y() - top) // cell)
        sel = (r, c) if 0 <= r < n and 0 <= c < n else None
        if sel != self.sel:
            self.sel = sel
            self.update()
        if sel:
            tot = self.cm[r].sum()
            k = self.cm[r, c]
            kind = "doğru" if r == c else "hata"
            QToolTip.showText(e.globalPosition().toPoint(),
                              f"Gerçek: {self.names[r]}\nTahmin: {self.names[c]}\n{k} / {tot} görüntü ({100*k/max(tot,1):.0f}%) · {kind}", self)

    def leaveEvent(self, _):
        self.sel = None
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n, left, top, cell = self._geom()
        norm = self.cm / np.maximum(self.cm.sum(1, keepdims=True), 1)
        for r in range(n):
            for c in range(n):
                v = norm[r, c]
                if r == c:
                    col = QColor(TEAL)
                    col.setAlphaF(0.12 + 0.88 * v)
                elif v > 0:
                    col = QColor(RED)
                    col.setAlphaF(min(1.0, 0.25 + 1.6 * v))
                else:
                    col = QColor("#F0ECE2")
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawRoundedRect(QRectF(left + c * cell + 0.8, top + r * cell + 0.8, cell - 1.6, cell - 1.6), 2.5, 2.5)
        if self.sel:
            r, c = self.sel
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(INK), 1.6))
            p.drawRect(QRectF(left + c * cell, top + r * cell, cell, cell))
        p.setFont(font(10))
        for i, nm in enumerate(self.names):
            short = CONF_SHORT.get(nm, nm)
            hi = self.sel and (self.sel[0] == i or self.sel[1] == i)
            p.setPen(QColor(INK) if hi else QColor(MUTED))
            p.drawText(QRectF(0, top + i * cell, left - 6, cell), Qt.AlignRight | Qt.AlignVCenter, short)
            p.save()
            p.translate(left + i * cell + cell / 2 + 4, top - 6)
            p.rotate(-55)
            p.drawText(QRectF(0, -cell / 2, 100, cell), Qt.AlignLeft | Qt.AlignVCenter, short)
            p.restore()

    def top_confusions(self, k: int = 5):
        off = [(self.cm[r, c], r, c) for r in range(len(self.names)) for c in range(len(self.names)) if r != c and self.cm[r, c]]
        return sorted(off, reverse=True)[:k]


class RejectBars(QWidget):
    """Yemek-dışı veri kümelerinde reddedilme oranı (yüksek iyi) + gerçek yemeğin yanlış reddi (düşük iyi)."""

    def __init__(self, rejected: dict[str, float], false_reject: float):
        super().__init__()
        self.items = list(rejected.items())
        self.fr = false_reject
        self.setFixedHeight(30 * (len(self.items) + 1) + 12)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        nw = 150
        rows = [(k, v, TEAL, "reddedildi") for k, v in self.items] + [("Gerçek yemek (yanlış red)", self.fr, RED, "")]
        for i, (k, v, col, _s) in enumerate(rows):
            y = i * 30
            p.setFont(font(12))
            p.setPen(QColor(INK))
            p.drawText(QRectF(0, y, nw, 24), Qt.AlignLeft | Qt.AlignVCenter, k)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#ECE7DB"))
            p.drawRoundedRect(QRectF(nw, y + 6, w - nw - 52, 12), 6, 6)
            p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(nw, y + 6, max(8, (w - nw - 52) * v), 12), 6, 6)
            p.setFont(font(12, bold=True))
            p.setPen(QColor(INK))
            p.drawText(QRectF(w - 48, y, 48, 24), Qt.AlignRight | Qt.AlignVCenter, f"%{v*100:.0f}")


# ------------------------------------------------------------------ "nasıl çalışıyor" çizimleri
class FlowDiagram(QWidget):
    """Bir fotoğrafın ada dönüşme yolu: 6 durak."""
    NODES = [("Fotoğraf", "her boyut,\ntelefon ya da web"),
             ("Hazırlık", "boyutlandır, merkezi\nkırp, normalize et"),
             ("CNN", "evrişim katmanları\nözellik çıkarır"),
             ("Skorlar", "her yemek için\nbir ham puan"),
             ("Olasılık", "softmax: puanlar\ntoplamı 1 olur"),
             ("Karar", "yemek mi?\nad ya da «Tanımıyorum»")]

    def __init__(self):
        super().__init__()
        self.setFixedHeight(150)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n = len(self.NODES)
        w = self.width()
        gap = 22
        bw = (w - gap * (n - 1)) / n
        for i, (t, d) in enumerate(self.NODES):
            x = i * (bw + gap)
            box = QRectF(x, 8, bw, 134)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("white"))
            p.drawRoundedRect(box, 16, 16)
            accent = QColor(RED) if i in (2, 5) else QColor(TEAL)
            p.setBrush(accent)
            p.drawRoundedRect(QRectF(x, 8, bw, 6), 3, 3)
            mo.draw_star8(p, x + 26, 46, 15, accent)
            p.setFont(font(13, bold=True))
            p.setPen(QColor("white"))
            p.drawText(QRectF(x + 11, 34, 30, 24), Qt.AlignCenter, str(i + 1))
            p.setFont(font(18, serif=True))
            p.setPen(QColor(INK))
            p.drawText(QRectF(x + 48, 32, bw - 52, 28), Qt.AlignLeft | Qt.AlignVCenter, t)
            p.setFont(font(12))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(x + 12, 70, bw - 20, 66), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, d)
            if i < n - 1:
                ax = x + bw + gap / 2
                p.setPen(QPen(QColor(RED), 2))
                p.drawLine(QPointF(ax - 7, 75), QPointF(ax + 7, 75))
                p.drawLine(QPointF(ax + 2, 69), QPointF(ax + 7, 75))
                p.drawLine(QPointF(ax + 2, 81), QPointF(ax + 7, 75))


class CnnStages(QWidget):
    """Özellik haritalarının küçülüp derinleşmesi (resnet18 @224 örneği) ve her aşamada ne öğrenildiği."""
    STAGES = [("Giriş", "224×224×3", "ham piksel", 224, 3),
              ("Aşama 1", "56×56×64", "kenar, renk", 56, 64),
              ("Aşama 2", "28×28×128", "doku (tane, yağ parlaması)", 28, 128),
              ("Aşama 3", "14×14×256", "parça (kenar, yaprak, kabuk)", 14, 256),
              ("Aşama 4", "7×7×512", "bütün yemek, tabak bağlamı", 7, 512)]

    def __init__(self):
        super().__init__()
        self.setFixedHeight(220)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n = len(self.STAGES)
        w = self.width()
        colw = w / n
        for i, (name, dims, what, sp, ch) in enumerate(self.STAGES):
            cx = colw * i + colw / 2
            hgt = 20 + 90 * math.sqrt(sp / 224)
            dep = 10 + 38 * math.sqrt(ch / 512)
            top = 96 - hgt / 2
            x0 = cx - dep / 2
            col = QColor(TEAL) if i < n - 1 else QColor(RED)
            p.setPen(QPen(QColor(255, 255, 255, 200), 1.2))
            p.setBrush(col.lighter(125))
            p.drawRoundedRect(QRectF(x0 + 8, top - 8, dep, hgt), 4, 4)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(x0, top, dep, hgt), 4, 4)
            p.setFont(font(14, serif=True))
            p.setPen(QColor(INK))
            p.drawText(QRectF(colw * i, 150, colw, 22), Qt.AlignCenter, name)
            p.setFont(font(11, bold=True))
            p.setPen(QColor(col).darker(115))
            p.drawText(QRectF(colw * i, 170, colw, 16), Qt.AlignCenter, dims)
            p.setFont(font(11))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(colw * i + 6, 186, colw - 12, 32), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, what)
            if i < n - 1:
                p.setPen(QPen(QColor("#C9C2B0"), 1.6))
                p.drawLine(QPointF(cx + dep / 2 + 16, 96), QPointF(cx + colw - dep / 2 - 6, 96))


def make_card(inner, margins=(22, 20, 22, 20)) -> QWidget:
    from PySide6.QtWidgets import QFrame
    f = QFrame()
    f.setObjectName("card")
    inner.setContentsMargins(*margins)
    f.setLayout(inner)
    soft_shadow(f)
    return f


def card_title(text: str, sub: str = "") -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 4)
    st = QLabel()
    from PySide6.QtGui import QPixmap
    pm = QPixmap(26, 26)
    pm.fill(Qt.transparent)
    q = QPainter(pm)
    q.setRenderHint(QPainter.Antialiasing)
    mo.draw_star8(q, 13, 13, 12, QColor(RED))
    mo.draw_star8(q, 13, 13, 5, QColor("white"))
    q.end()
    st.setPixmap(pm)
    col = QVBoxLayout()
    col.setSpacing(0)
    t = QLabel(text)
    t.setStyleSheet(f"font-family: 'DM Serif Display'; font-size: 22px; color: {INK};")
    col.addWidget(t)
    if sub:
        s = QLabel(sub)
        s.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        col.addWidget(s)
    lay.addWidget(st)
    lay.addLayout(col)
    lay.addStretch(1)
    return w
