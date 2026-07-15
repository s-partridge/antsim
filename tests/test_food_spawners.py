"""Tests for food spawners"""

import random

from antsim import config
from antsim.food import Food
from antsim.food_spawner import (
    FoodSpawner, RandomFoodSpawner, ClusteredFoodSpawner
)

MIN_X = 0
MIN_Y = 0
MAX_X = 720
MAX_Y = 1280
MARGIN = config.FOOD_RADIUS
NUCLEUS_COUNT = 10
SIGMA = 12

ITERATIONS = 10000

def test_random_food_spawned_in_bounds():
    spawner = RandomFoodSpawner(MIN_X, MIN_Y, MAX_X, MAX_Y, MARGIN)

    for i in range(ITERATIONS):
        food = spawner.spawn_food()

        assert(spawner.within_bounds(food.x, food.y))


def test_clustered_food_nuclei_spawned_in_bounds():
    for i in range(ITERATIONS):
        spawner = ClusteredFoodSpawner(MIN_X, MIN_Y, MAX_X, MAX_Y, MARGIN, NUCLEUS_COUNT, SIGMA)

        for nucleus in spawner.nuclei:
            assert(spawner.within_bounds(nucleus[0], nucleus[1]))


def test_clustered_food_spawned_in_bounds():
    for i in range(ITERATIONS // 100):
        spawner = ClusteredFoodSpawner(MIN_X, MIN_Y, MAX_X, MAX_Y, MARGIN, NUCLEUS_COUNT, SIGMA)
    
        for j in range(ITERATIONS // 10):
            food = spawner.spawn_food()

            assert(spawner.within_bounds(food.x, food.y))