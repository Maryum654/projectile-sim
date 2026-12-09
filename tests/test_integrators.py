"""Tests for the explicit Euler vacuum integrator.

The reference solution is the closed-form vacuum trajectory from
``src.analytical`` (and the derivation in ``tests/test_analytical.py``):

    x(t)  = v0 * cos(theta) * t
    y(t)  = y0 + v0 * sin(theta) * t - 0.5 * g * t**2
    vx(t) = v0 * cos(theta)
    vy(t) = v0 * sin(theta) - g * t
"""

import math

import pytest

from src.analytical import DEFAULT_GRAVITY, flight_time
from src.integrators import State, euler_step, rk4_step, vacuum_derivative
from src.vector import Vector2D

V0 = 20.0
THETA_DEG = 45.0
G = DEFAULT_GRAVITY


def initial_state(v0=V0, theta_deg=THETA_DEG, y0=0.0):
    theta = math.radians(theta_deg)
    return State(
        position=Vector2D(0.0, y0),
        velocity=Vector2D(v0 * math.cos(theta), v0 * math.sin(theta)),
    )


def integrate_to(t_end, h, g=G):
    """Integrate from t = 0 to t_end with step size near h.

    The last step is shortened so the loop stops exactly at t_end. That
    keeps the comparison with the closed form at a fixed time honest.
    """
    steps = max(1, int(round(t_end / h)))
    h = t_end / steps
    state = initial_state()
    for _ in range(steps):
        state = euler_step(state, h, g)
    return state


def test_vacuum_derivative():
    state = initial_state()
    derivative = vacuum_derivative(state, g=G)

    assert derivative.position.x == state.velocity.x
    assert derivative.position.y == state.velocity.y
    assert derivative.velocity.x == 0.0
    assert derivative.velocity.y == -G


def test_euler_one_step_hand_check():
    # v0 = 20 m/s at 45 deg, so vx0 = vy0 = 20/sqrt(2) = 14.1421356237...
    # With h = 0.01 s:
    #   x1  = 0 + h * vx0 = 0.141421356237...
    #   y1  = 0 + h * vy0 = 0.141421356237...
    #   vx1 = vx0
    #   vy1 = vy0 - g*h = 14.1421356237... - 0.09807
    h = 0.01
    state = euler_step(initial_state(), h, g=G)

    assert state.position.x == pytest.approx(0.1414213562373095, abs=1e-12)
    assert state.position.y == pytest.approx(0.1414213562373095, abs=1e-12)
    assert state.velocity.x == pytest.approx(14.142135623730951, abs=1e-12)
    assert state.velocity.y == pytest.approx(14.044065623730951, abs=1e-12)


def test_euler_accuracy_at_fixed_time():
    # Stop at T = half the flight time. This is deliberately *not* the
    # landing event: the trajectory is smooth there, so the error is the
    # integrator's own O(h) error rather than a mismatched event time.
    t_end = 0.5 * flight_time(V0, THETA_DEG, 0.0, G)
    state = integrate_to(t_end, 0.001)

    theta = math.radians(THETA_DEG)
    expected_x = V0 * math.cos(theta) * t_end
    expected_y = V0 * math.sin(theta) * t_end - 0.5 * G * t_end**2

    # Horizontal velocity is constant in vacuum, so Euler reproduces x
    # exactly. The vertical error is about 0.5*g*T*h ~ 7e-3 m here.
    assert state.position.x == pytest.approx(expected_x, abs=1e-12)
    assert state.position.y == pytest.approx(expected_y, abs=0.01)


def test_euler_global_error_is_first_order_at_fixed_time():
    # Halving h should halve the error. Comparing at a fixed T (not the
    # landing event) keeps this ratio close to 2 instead of mixing in the
    # O(h) error in the computed flight time.
    t_end = 0.5 * flight_time(V0, THETA_DEG, 0.0, G)
    theta = math.radians(THETA_DEG)
    expected_y = V0 * math.sin(theta) * t_end - 0.5 * G * t_end**2

    error_coarse = abs(integrate_to(t_end, 0.005).position.y - expected_y)
    error_fine = abs(integrate_to(t_end, 0.0025).position.y - expected_y)

    assert error_coarse / error_fine == pytest.approx(2.0, rel=0.02)


# ---------------------------------------------------------------------------
# RK4
# ---------------------------------------------------------------------------


def integrate_rk4_to(t_end, h, g=G):
    """Integrate from t = 0 to t_end with RK4, landing exactly on t_end."""
    steps = max(1, int(round(t_end / h)))
    h = t_end / steps
    state = initial_state()
    for _ in range(steps):
        state = rk4_step(state, h, g)
    return state


def test_rk4_one_step_matches_hand_computed_vacuum_update():
    # For constant acceleration, one RK4 step is exact:
    #   x1  = x0 + h*vx0
    #   y1  = y0 + h*vy0 - 0.5*g*h**2
    #   vx1 = vx0
    #   vy1 = vy0 - g*h
    # With v0 = 20 m/s at 45 deg and h = 0.01 s, these are the hand values.
    h = 0.01
    state = rk4_step(initial_state(), h, g=G)

    assert state.position.x == pytest.approx(0.1414213562373095, abs=1e-12)
    assert state.position.y == pytest.approx(0.1409310062373095, abs=1e-12)
    assert state.velocity.x == pytest.approx(14.142135623730951, abs=1e-12)
    assert state.velocity.y == pytest.approx(14.044065623730951, abs=1e-12)


def test_rk4_matches_analytical_at_fixed_time():
    # Fixed T, not the landing event: both solutions are evaluated at the
    # same clock time.
    t_end = 0.5 * flight_time(V0, THETA_DEG, 0.0, G)
    state = integrate_rk4_to(t_end, 0.001)

    theta = math.radians(THETA_DEG)
    expected_x = V0 * math.cos(theta) * t_end
    expected_y = V0 * math.sin(theta) * t_end - 0.5 * G * t_end**2
    expected_vx = V0 * math.cos(theta)
    expected_vy = V0 * math.sin(theta) - G * t_end

    assert state.position.x == pytest.approx(expected_x, abs=1e-9)
    assert state.position.y == pytest.approx(expected_y, abs=1e-9)
    assert state.velocity.x == pytest.approx(expected_vx, abs=1e-9)
    assert state.velocity.y == pytest.approx(expected_vy, abs=1e-9)


@pytest.mark.parametrize("h", [0.1, 0.05, 0.01, 0.001])
def test_rk4_is_exact_for_constant_acceleration_regardless_of_step_size(h):
    # RK4 is exact for constant acceleration, so there is no truncation
    # error to measure in vacuum. The factor-of-16 convergence check belongs
    # with a nonlinear force such as drag.
    t_end = 0.5 * flight_time(V0, THETA_DEG, 0.0, G)
    state = integrate_rk4_to(t_end, h)

    theta = math.radians(THETA_DEG)
    expected_y = V0 * math.sin(theta) * t_end - 0.5 * G * t_end**2
    expected_vy = V0 * math.sin(theta) - G * t_end

    assert state.position.y == pytest.approx(expected_y, abs=1e-9)
    assert state.velocity.y == pytest.approx(expected_vy, abs=1e-9)


def test_rk4_uses_gravity_parameter_at_all_stages():
    # A different g must be passed through all four slope evaluations.
    g = 1.62
    h = 0.01
    state = rk4_step(initial_state(), h, g=g)

    expected_y = 14.142135623730951 * h - 0.5 * g * h**2
    expected_vy = 14.142135623730951 - g * h

    assert state.position.y == pytest.approx(expected_y, abs=1e-12)
    assert state.velocity.y == pytest.approx(expected_vy, abs=1e-12)
