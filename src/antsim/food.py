"""
The food entity.

Classes:
    Food: A food pellet in the world
"""

from beatclicker.engine.game_element import GameElement


class Food(GameElement):
    """
    A food pellet. Eaten pellets are respawned in place at a new position.

    A passive entity in the element tree: it is a child of World but
    carries no behavior of its own (updatable=False), existing in the
    graph so world contents are uniformly enumerable and lifecycle-managed.
    """

    def __init__(self, x: float, y: float) -> None:
        """
        Initialize the pellet.

        :param x: Position in pixels
        :type x: float
        :param y: Position in pixels
        :type y: float
        """
        super().__init__(name="Food", updatable=False)
        self.x = x
        self.y = y
