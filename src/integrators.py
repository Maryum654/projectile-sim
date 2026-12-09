from src.vector import Vector2D

DEFAULT_GRAVITY = 9.807

class State:
    def __init__(self, position, velocity):
        self.position = position
        self.velocity = velocity


def vacuum_derivative(state, g=DEFAULT_GRAVITY):
    return State(
        position=state.velocity,
        velocity=Vector2D(0.0, -g)
        )


def euler_step(state, h, g=DEFAULT_GRAVITY):
    derivative = vacuum_derivative(state, g)
    new_position = state.position + derivative.position * h
    new_velocity = state.velocity + derivative.velocity * h
    return State(position=new_position, velocity=new_velocity)
