import pytest
from src.vector import Vector2D


def test_magnitude_of_3_4_5_triangle():
    assert Vector2D(3, 4).magnitude() == 5.0


def test_dot_product():
    assert Vector2D(1, 2).dot(Vector2D(3, 4)) == 11


def test_unit_vector_of_3_4_5():
    unit_vector = Vector2D(3, 4).unit()
    assert unit_vector.x == pytest.approx(0.6)
    assert unit_vector.y == pytest.approx(0.8)


def test_unit_vector_has_magnitude_of_1():
    assert Vector2D(3, 4).unit().magnitude() == pytest.approx(1.0)


def test_unit_vector_of_zero_vector_raises_value_error():
    with pytest.raises(ValueError):
        Vector2D(0, 0).unit()


def test_add():
    v1 = Vector2D(1, 2)
    v2 = Vector2D(3, 4)
    result = v1 + v2
    assert result.x == 4
    assert result.y == 6


def test_sub():
    v1 = Vector2D(5, 7)
    v2 = Vector2D(2, 3)
    result = v1 - v2
    assert result.x == 3
    assert result.y == 4


def test_scalar_mul():
    v = Vector2D(2, 3)
    result = v * 3
    assert result.x == 6
    assert result.y == 9


def test_scalar_rmul():
    v = Vector2D(2, 3)
    result = 3 * v
    assert result.x == 6
    assert result.y == 9


def test_repr():
    v = Vector2D(1.5, 2.5)
    assert repr(v) == "Vector2D(1.5, 2.5)"
