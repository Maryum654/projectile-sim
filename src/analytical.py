import math

DEFAULT_GRAVITY = 9.807


def apex_height(v0, theta_deg, y0=0.0, g=DEFAULT_GRAVITY):
    theta_rad = math.radians(theta_deg)
    vy0 = v0 * math.sin(theta_rad)
    return y0 + (vy0**2) / (2 * g)


def flight_time(v0, theta_deg, y0=0.0, g=DEFAULT_GRAVITY):
    theta_rad = math.radians(theta_deg)
    vy0 = v0 * math.sin(theta_rad)
    t_flight = (vy0 + math.sqrt((vy0**2) + 2 * g * y0)) / g
    return t_flight


def horizontal_range(v0, theta_deg, y0=0.0, g=DEFAULT_GRAVITY):
    theta_rad = math.radians(theta_deg)
    return (v0 * math.cos(theta_rad)) * flight_time(v0, theta_deg, y0, g)
