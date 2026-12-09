from src.vector import Vector2D

DEFAULT_GRAVITY = 9.807


class State:
    def __init__(self, position, velocity):
        self.position = position
        self.velocity = velocity

    def __add__(self, other):
        return State(self.position + other.position, self.velocity + other.velocity)

    def __mul__(self, scalar):
        return State(self.position * scalar, self.velocity * scalar)

    def __rmul__(self, scalar):
        return self.__mul__(scalar)


def vacuum_derivative(state, g=DEFAULT_GRAVITY):
    return State(position=state.velocity, velocity=Vector2D(0.0, -g))


def euler_step(state, h, g=DEFAULT_GRAVITY):
    derivative = vacuum_derivative(state, g)
    new_position = state.position + derivative.position * h
    new_velocity = state.velocity + derivative.velocity * h
    return State(position=new_position, velocity=new_velocity)


def rk4_step(state, h, g=DEFAULT_GRAVITY):
    k1 = vacuum_derivative(state, g)
    k2 = vacuum_derivative(state + k1 * (h / 2), g)
    k3 = vacuum_derivative(state + k2 * (h / 2), g)
    k4 = vacuum_derivative(state + k3 * (h), g)
    return state + (k1 + 2 * k2 + 2 * k3 + k4) * (h / 6)
