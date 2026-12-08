import math


class Vector2D:
    def __init__(self, x=0.0, y=0.0):
        self.x = float(x)
        self.y = float(y)

    def __add__(self, other):
        return Vector2D(self.x + other.x, self.y + other.y)

    def __sub__(self, other):
        return Vector2D(self.x - other.x, self.y - other.y)

    def __repr__(self):
        return f"Vector2D({self.x}, {self.y})"  # allows to print the vector as text, same as String function in Java, f"..." formatted string

    def __mul__(self, scalar):
        return Vector2D(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar):
        return self.__mul__(scalar)

    def magnitude(self):
        return math.sqrt(self.x**2 + self.y**2)

    def dot(self, other):
        return self.x * other.x + self.y * other.y

    def unit(self):
        mag = self.magnitude()
        if mag == 0:
            raise ValueError("Cannot compute the unit vector of a zero vector ")
        return Vector2D(self.x / mag, self.y / mag)
