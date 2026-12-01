"""Turn physical profile units into the exact fields consumed by the benchmark."""
from math import atan, degrees, exp, isfinite, radians, tan


def focal_fovy(base_fovy_deg: float, focal_scale: float) -> float:
    """Vertical FOV in degrees for a scaled pinhole focal length at fixed image size."""
    if not 0 < base_fovy_deg < 180 or not isfinite(focal_scale) or focal_scale <= 0:
        raise ValueError("Expected FOV in (0, 180) degrees and positive finite focal scale")
    return degrees(2 * atan(tan(radians(base_fovy_deg) / 2) / focal_scale))


def dynamics_profile(
    *, physics_hz: float = 240.0, control_hz: float = 30.0, delay_seconds: float = 0.0,
    smoothing_tau_s: float = 0.0, controller_gain_scale: float = 1.0, action_scale: float = 1.0,
) -> dict:
    """Compile a time-domain profile against the nominal reference physics clock."""
    values = (physics_hz, control_hz, delay_seconds, smoothing_tau_s, controller_gain_scale, action_scale)
    if not all(isfinite(v) for v in values):
        raise ValueError("All dynamics parameters must be finite")
    if min(physics_hz, control_hz, controller_gain_scale) <= 0 or min(delay_seconds, smoothing_tau_s) < 0:
        raise ValueError("Expected positive clock rates and joint gain, and non-negative delay and smoothing")
    steps = max(1, round(physics_hz / control_hz))
    actual_nominal_rate = physics_hz / steps
    interval = 1 / actual_nominal_rate
    delay_steps = round(delay_seconds / interval)
    return dict(
        physics_hz=float(physics_hz), control_hz=float(control_hz), requested_control_hz=float(control_hz),
        realized_control_hz=actual_nominal_rate, ee_servo_steps=steps, control_dt_s=interval,
        delay_seconds=float(delay_seconds), control_delay_steps=delay_steps,
        realized_delay_seconds=delay_steps * interval, smoothing_tau_s=float(smoothing_tau_s),
        action_smoothing_alpha=1.0 if smoothing_tau_s == 0 else 1 - exp(-interval / smoothing_tau_s),
        controller_gain_scale=float(controller_gain_scale), action_scale=float(action_scale),
        record_timestamps=True,
    )

