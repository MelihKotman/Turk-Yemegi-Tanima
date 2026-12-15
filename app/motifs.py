"""Türk motifleri: QPainter ile çizilen çini/Selçuklu deseni ve lale. Görsel dosya gerekmez."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen

# Çini paleti
COBALT = QColor("#0B5A5E")
COBALT_L = QColor("#12878A")
TURQ = QColor("#12A8A4")
TURQ_D = QColor("#0A7C7C")
RED = QColor("#D7192D")
GOLD = QColor("#C9A24B")
CREAM = QColor("#FBF5E9")
INK = QColor("#1E2A32")
GREEN = QColor("#2E7D5B")


def star8_path(cx: float, cy: float, R: float) -> QPainterPath:
    """Sekiz köşeli yıldız (iki kareden oluşan Selçuklu yıldızı)."""
    r = R * 0.765
    path = QPainterPath()
    for i in range(16):
        ang = math.pi / 8 * i - math.pi / 2
        rad = R if i % 2 == 0 else r
        pt = QPointF(cx + rad * math.cos(ang), cy + rad * math.sin(ang))
        path.moveTo(pt) if i == 0 else path.lineTo(pt)
    path.closeSubpath()
    return path


def draw_star8(p: QPainter, cx, cy, R, fill: QColor, line: QColor | None = None, lw: float = 1.2):
    p.setBrush(QBrush(fill))
    p.setPen(QPen(line, lw) if line else Qt.NoPen)
    p.drawPath(star8_path(cx, cy, R))


def draw_diamond(p: QPainter, cx, cy, r, fill: QColor):
    path = QPainterPath()
    path.moveTo(cx, cy - r); path.lineTo(cx + r, cy); path.lineTo(cx, cy + r); path.lineTo(cx - r, cy)
    path.closeSubpath()
    p.setBrush(QBrush(fill)); p.setPen(Qt.NoPen)
    p.drawPath(path)


def _petal(cx, base_y, top_y, half_w, lean=0.0) -> QPainterPath:
    path = QPainterPath()
    tip = QPointF(cx + lean, top_y)
    path.moveTo(cx, base_y)
    path.cubicTo(cx - half_w * 1.5, base_y - (base_y - top_y) * 0.15, cx - half_w * 0.9 + lean * 0.4,
                 top_y + (base_y - top_y) * 0.35, tip.x(), tip.y())
    path.cubicTo(cx + half_w * 0.9 + lean * 0.4, top_y + (base_y - top_y) * 0.35,
                 cx + half_w * 1.5, base_y - (base_y - top_y) * 0.15, cx, base_y)
    path.closeSubpath()
    return path


def draw_tulip(p: QPainter, cx, cy, h, flower: QColor = RED, outline: QColor = GOLD, stem: QColor = GREEN):
    """Lale: üç yaprak (taç) + sap + iki yaprak. cy = merkez, h = toplam yükseklik."""
    top, bottom = cy - h / 2, cy + h / 2
    flower_base = top + h * 0.52
    w = h * 0.17
    p.setPen(Qt.NoPen)
    p.setBrush(stem)
    p.drawRoundedRect(QRectF(cx - h * 0.018, flower_base - h * 0.02, h * 0.036, bottom - flower_base), 2, 2)
    for sgn in (-1, 1):                                       # yapraklar
        leaf = QPainterPath()
        y0 = bottom - h * 0.02
        leaf.moveTo(cx, y0)
        leaf.cubicTo(cx + sgn * h * 0.30, y0 - h * 0.05, cx + sgn * h * 0.34, y0 - h * 0.32,
                     cx + sgn * h * 0.22, y0 - h * 0.40)
        leaf.cubicTo(cx + sgn * h * 0.20, y0 - h * 0.20, cx + sgn * h * 0.08, y0 - h * 0.08, cx, y0)
        p.drawPath(leaf)
    pen = QPen(outline, max(1.0, h * 0.02))
    p.setPen(pen)
    p.setBrush(flower.darker(112))
    p.drawPath(_petal(cx, flower_base, top + h * 0.06, w, -w * 0.9))   # sol
    p.drawPath(_petal(cx, flower_base, top + h * 0.06, w, w * 0.9))    # sağ
    p.setBrush(flower)
    p.drawPath(_petal(cx, flower_base + h * 0.01, top, w * 1.05, 0))   # orta


def tile_pattern(p: QPainter, rect: QRectF, cell: float = 54, star: QColor | None = None,
                 dia: QColor | None = None):
    """Yıldız + eşkenar dörtgen çini deseni (yarı saydam renklerle çağrılır)."""
    star = star or QColor(255, 255, 255, 14)
    dia = dia or QColor(255, 255, 255, 10)
    p.save()
    p.setClipRect(rect)
    cols = int(rect.width() // cell) + 2
    rows = int(rect.height() // cell) + 2
    for r in range(rows):
        for c in range(cols):
            cx, cy = rect.left() + c * cell, rect.top() + r * cell
            draw_star8(p, cx, cy, cell * 0.36, star)
            draw_diamond(p, cx + cell / 2, cy + cell / 2, cell * 0.12, dia)
    p.restore()


def border_band(p: QPainter, rect: QRectF, fg: QColor = GOLD, bg: QColor | None = None):
    """İnce süs bandı: altın çizgiler arasında yıldız ve baklava dizisi."""
    p.save()
    if bg is not None:
        p.fillRect(rect, bg)
    p.setPen(QPen(fg, 1.4))
    p.drawLine(QPointF(rect.left(), rect.top() + 1), QPointF(rect.right(), rect.top() + 1))
    p.drawLine(QPointF(rect.left(), rect.bottom() - 1), QPointF(rect.right(), rect.bottom() - 1))
    step = rect.height() * 1.15
    cy = rect.center().y()
    x = rect.left() + step / 2
    i = 0
    while x < rect.right():
        if i % 2 == 0:
            draw_star8(p, x, cy, rect.height() * 0.36, fg)
        else:
            draw_diamond(p, x, cy, rect.height() * 0.2, fg.lighter(120))
        x += step / 1.2
        i += 1
    p.restore()


def draw_logo(p: QPainter, cx: float, cy: float, R: float):
    """Uygulama logosu: turkuaz halka içinde krem zemin, soluk Selçuklu yıldızı ve kırmızı lale."""
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0, 40))
    p.drawEllipse(QPointF(cx + R * 0.04, cy + R * 0.08), R, R)
    p.setBrush(TURQ_D)
    p.drawEllipse(QPointF(cx, cy), R, R)
    p.setBrush(CREAM)
    p.drawEllipse(QPointF(cx, cy), R * 0.86, R * 0.86)
    draw_star8(p, cx, cy, R * 0.80, QColor(18, 168, 164, 38), TURQ, max(1.0, R * 0.03))
    draw_tulip(p, cx, cy + R * 0.02, R * 1.18, RED, QColor(0, 0, 0, 0), GREEN)
    p.restore()


def render_logo_png(path: str, size: int = 512):
    from PySide6.QtGui import QImage
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    q = QPainter(img)
    q.setRenderHint(QPainter.Antialiasing)
    draw_logo(q, size / 2, size / 2, size * 0.47)
    q.end()
    img.save(path)


def kilim_band(p: QPainter, rect: QRectF):
    """İnce kilim şeridi: kırmızı ve turkuaz baklava dizisi (modern, sade)."""
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#EFE9DA"))
    p.drawRect(rect)
    h = rect.height()
    step = h * 1.7
    x, i = rect.left() + step / 2, 0
    while x < rect.right() + step:
        col = RED if i % 2 == 0 else TURQ
        draw_diamond(p, x, rect.center().y(), h * 0.42, col)
        draw_diamond(p, x, rect.center().y(), h * 0.16, CREAM)
        x += step
        i += 1
    p.restore()
