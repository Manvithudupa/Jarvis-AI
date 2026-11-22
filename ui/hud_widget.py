"""The central animated HUD core, drawn with QPainter."""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPen,
    QRadialGradient,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from app.models import AssistantState
from ui import styles


class HudWidget(QWidget):
    """A lightweight, state-colored reactor-style core."""

    def __init__(self, assistant_name: str, parent=None) -> None:
        super().__init__(parent)
        self._assistant_name = assistant_name.upper()[:12]
        self._state = AssistantState.READY
        self._phase = 0.0
        self.setMinimumSize(300, 300)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(80)

    def set_state(self, state: AssistantState | str) -> None:
        try:
            resolved = (
                state
                if isinstance(state, AssistantState)
                else AssistantState(state)
            )
        except ValueError:
            resolved = AssistantState.READY
        self._state = resolved
        active = resolved.value in styles.ACTIVE_STATES
        self._timer.setInterval(33 if active else 80)
        self.update()

    def _tick(self) -> None:
        active = self._state.value in styles.ACTIVE_STATES
        self._phase += 1.7 if active else 0.55
        self.update()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        self._timer.start(33 if self._state.value in styles.ACTIVE_STATES else 80)
        super().showEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        side = min(self.width(), self.height())
        if side < 20:
            return

        painter.translate(self.width() / 2, self.height() / 2)
        color = QColor(styles.color_for_state(self._state))
        active = self._state.value in styles.ACTIVE_STATES
        pulse = 0.5 + 0.5 * math.sin(self._phase * 0.9)
        outer = side * 0.47

        # Faint containment rings.
        for radius, alpha in (
            (outer, 38),
            (outer * 0.86, 26),
            (outer * 0.62, 22),
        ):
            ring = QColor(color)
            ring.setAlpha(alpha)
            painter.setPen(QPen(ring, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(0, 0), radius, radius)

        # Slowly rotating tick ring.
        painter.save()
        painter.rotate(self._phase * 0.6)
        tick = QColor(color)
        tick.setAlpha(72)
        painter.setPen(QPen(tick, 1))
        for index in range(48):
            angle = math.radians(index * 7.5)
            inner = outer * 0.90
            length = 6 if index % 4 == 0 else 3
            painter.drawLine(
                QPointF(
                    math.cos(angle) * inner,
                    math.sin(angle) * inner,
                ),
                QPointF(
                    math.cos(angle) * (inner + length),
                    math.sin(angle) * (inner + length),
                ),
            )
        painter.restore()

        # Glowing arcs.
        arc_rect = QRectF(-outer * 0.74, -outer * 0.74, outer * 1.48, outer * 1.48)
        for direction, offset, span, width, alpha in (
            (1, 0, 74, 4, 235),
            (1, 150, 28, 2, 130),
            (-1, 210, 52, 2, 160),
        ):
            painter.save()
            painter.rotate(self._phase * 0.9 * direction + offset)
            glow = QColor(color)
            glow.setAlpha(32)
            painter.setPen(
                QPen(
                    glow,
                    width + 5,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            painter.drawArc(arc_rect, 0, int(span * 16))
            arc = QColor(color)
            arc.setAlpha(alpha)
            painter.setPen(
                QPen(
                    arc,
                    width,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            painter.drawArc(arc_rect, 0, int(span * 16))
            painter.restore()

        # Inner reactor.
        core_radius = outer * (0.28 + 0.025 * pulse if active else 0.28)
        gradient = QRadialGradient(0, 0, core_radius * 1.9)
        center_color = QColor(color)
        center_color.setAlpha(120 if active else 70)
        edge_color = QColor(color)
        edge_color.setAlpha(0)
        gradient.setColorAt(0.0, center_color)
        gradient.setColorAt(0.55, QColor(10, 34, 48, 170))
        gradient.setColorAt(1.0, edge_color)
        painter.setBrush(gradient)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(0, 0), core_radius * 1.9, core_radius * 1.9)

        core_pen = QColor(color)
        core_pen.setAlpha(220)
        painter.setPen(QPen(core_pen, 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(0, 0), core_radius, core_radius)

        inner_ring = QColor(color)
        inner_ring.setAlpha(95)
        painter.setPen(QPen(inner_ring, 1))
        painter.drawEllipse(
            QPointF(0, 0), core_radius * 0.72, core_radius * 0.72
        )

        # Crosshair hairlines.
        hair = QColor(color)
        hair.setAlpha(60)
        painter.setPen(QPen(hair, 1))
        painter.drawLine(
            QPointF(-core_radius * 1.55, 0),
            QPointF(-core_radius * 1.08, 0),
        )
        painter.drawLine(
            QPointF(core_radius * 1.08, 0),
            QPointF(core_radius * 1.55, 0),
        )
        painter.drawLine(
            QPointF(0, -core_radius * 1.55),
            QPointF(0, -core_radius * 1.08),
        )
        painter.drawLine(
            QPointF(0, core_radius * 1.08),
            QPointF(0, core_radius * 1.55),
        )

        # Name plate.
        font = QFont("Consolas", 8)
        font.setBold(True)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.5)
        painter.setFont(font)
        name_color = QColor(styles.TEXT)
        name_color.setAlpha(220)
        painter.setPen(name_color)
        painter.drawText(
            QRectF(-outer, core_radius * 0.32, outer * 2, 18),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            self._assistant_name,
        )
