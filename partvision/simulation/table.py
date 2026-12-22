"""Shared table dimensions in metres."""

TILE = 1.2
HALF_X, HALF_Y = 2 * TILE, 1.5 * TILE
LEVELS = ("独立分布", "轻微粘连", "交叠堆放")


def zone(x, y):
    return min(3, max(0, int((x + HALF_X) / TILE))), min(
        2, max(0, int((HALF_Y - y) / TILE))
    )
