"""
The food entity.

Classes:
    Food: A food pellet position
"""


class Food:
    """A food pellet. Eaten pellets are respawned in place at a new position."""

    __slots__ = ("x", "y")

    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
