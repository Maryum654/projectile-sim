"""Ground-truth tests for the vacuum projectile equations.

Reference derivation (flat ground at y = 0, launch from (0, y0)):

    x(t)  = v0 * cos(theta) * t
    y(t)  = y0 + v0 * sin(theta) * t - 0.5 * g * t**2
    vy(t) = v0 * sin(theta) - g * t

Apex (vy = 0):
    t_apex = v0 * sin(theta) / g
    H      = y0 + (v0 * sin(theta))**2 / (2 * g)

Flight time (y = 0, positive root):
    t = (v0 * sin(theta) + sqrt((v0 * sin(theta))**2 + 2 * g * y0)) / g

Range:
    R = v0 * cos(theta) * t

Checkpoint: v0 = 20 m/s, theta = 45 deg, g = 9.807 m/s**2.
"""

import math

import pytest

from src.analytical import apex_height, flight_time, horizontal_range

V0 = 20.0
THETA_DEG = 45.0
G = 9.807

# Hand-computed checkpoints for v0 = 20 m/s, theta = 45 deg, g = 9.807 m/s**2.
APEX_Y0_0 = 10.196798205364
APEX_Y0_1_8 = 11.996798205364
FLIGHT_Y0_0 = 2.884090062961
FLIGHT_Y0_1_8 = 3.006199310384
RANGE_Y0_0 = 40.787192821454
RANGE_Y0_1_8 = 42.514078359415

ABS_TOL = 1e-9


@pytest.mark.parametrize(
    ("y0", "expected"),
    [
        (0.0, APEX_Y0_0),
        (1.8, APEX_Y0_1_8),
    ],
)
def test_apex_height_checkpoint(y0, expected):
    assert apex_height(V0, THETA_DEG, y0, g=G) == pytest.approx(expected, abs=ABS_TOL)


@pytest.mark.parametrize(
    ("y0", "expected"),
    [
        (0.0, FLIGHT_Y0_0),
        (1.8, FLIGHT_Y0_1_8),
    ],
)
def test_flight_time_checkpoint(y0, expected):
    assert flight_time(V0, THETA_DEG, y0, g=G) == pytest.approx(expected, abs=ABS_TOL)


@pytest.mark.parametrize(
    ("y0", "expected"),
    [
        (0.0, RANGE_Y0_0),
        (1.8, RANGE_Y0_1_8),
    ],
)
def test_horizontal_range_checkpoint(y0, expected):
    assert horizontal_range(V0, THETA_DEG, y0, g=G) == pytest.approx(
        expected, abs=ABS_TOL
    )


def test_apex_height_is_shifted_up_by_release_height():
    height_from_ground = apex_height(V0, THETA_DEG, 0.0, g=G)
    height_from_one_point_eight = apex_height(V0, THETA_DEG, 1.8, g=G)
    assert height_from_one_point_eight - height_from_ground == pytest.approx(
        1.8, abs=ABS_TOL
    )


def test_flight_time_from_ground_matches_symmetric_formula():
    expected = 2 * V0 * math.sin(math.radians(THETA_DEG)) / G
    assert flight_time(V0, THETA_DEG, 0.0, g=G) == pytest.approx(expected, abs=ABS_TOL)


def test_range_at_45_degrees_from_ground_is_v0_squared_over_g():
    assert horizontal_range(V0, THETA_DEG, 0.0, g=G) == pytest.approx(
        V0**2 / G, abs=ABS_TOL
    )


def test_range_is_symmetric_about_45_degrees_from_ground():
    low = horizontal_range(V0, 30.0, 0.0, g=G)
    high = horizontal_range(V0, 60.0, 0.0, g=G)
    assert low == pytest.approx(high, abs=ABS_TOL)


def test_range_equals_horizontal_speed_times_flight_time():
    time_of_flight = flight_time(V0, THETA_DEG, 1.8, g=G)
    horizontal_speed = V0 * math.cos(math.radians(THETA_DEG))
    assert horizontal_range(V0, THETA_DEG, 1.8, g=G) == pytest.approx(
        horizontal_speed * time_of_flight, abs=ABS_TOL
    )


def test_flight_time_increases_with_release_height():
    assert flight_time(V0, THETA_DEG, 1.8, g=G) > flight_time(V0, THETA_DEG, 0.0, g=G)


def test_vertical_launch_has_zero_range():
    theta = 90.0
    assert horizontal_range(V0, theta, 0.0, g=G) == pytest.approx(0.0, abs=ABS_TOL)
    assert apex_height(V0, theta, 0.0, g=G) == pytest.approx(
        V0**2 / (2 * G), abs=ABS_TOL
    )
    assert flight_time(V0, theta, 0.0, g=G) == pytest.approx(2 * V0 / G, abs=ABS_TOL)


def test_horizontal_launch_from_ground_has_zero_range_and_flight_time():
    assert horizontal_range(V0, 0.0, 0.0, g=G) == pytest.approx(0.0, abs=ABS_TOL)
    assert flight_time(V0, 0.0, 0.0, g=G) == pytest.approx(0.0, abs=ABS_TOL)
    assert apex_height(V0, 0.0, 0.0, g=G) == pytest.approx(0.0, abs=ABS_TOL)


def test_range_scales_inversely_with_gravity():
    earth_range = horizontal_range(V0, THETA_DEG, 0.0, g=G)
    double_gravity_range = horizontal_range(V0, THETA_DEG, 0.0, g=2 * G)
    assert earth_range == pytest.approx(2 * double_gravity_range, abs=ABS_TOL)
