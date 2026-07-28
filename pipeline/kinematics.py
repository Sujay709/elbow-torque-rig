import numpy as np

PHASE_NAMES = ["windup", "stride", "arm_cocking", "arm_acceleration", "arm_deceleration", "follow_through"]

PHASE_DURATIONS_S = {
  "windup": 1.00,
  "stride": 0.35,
  "arm_cocking": 0.125,
  "arm_acceleration": 0.05,
  "arm_deceleration": 0.15,
  "follow_through": 0.20,
}


def get_phase_durations(scale_factor=1.0, jitter=True, jitter_pct=0.10, rng=None):
  """
  Get phase durations, in seconds, for one pitch.

  scale_factor speeds up or slows down the whole pitch while keeping phases
  proportional to each other. jitter adds random per-phase noise on top of
  the scale so phases don't all stretch by the same exact ratio. Total pitch
  time is allowed to drift after jittering rather than being forced back to
  a fixed value.
  """
  if rng is None:
    rng = np.random.default_rng()

  durations = np.array([PHASE_DURATIONS_S[p] for p in PHASE_NAMES]) * scale_factor

  if jitter:
    noise = rng.uniform(-jitter_pct, jitter_pct, size=durations.shape)
    durations = durations * (1 + noise)

  return dict(zip(PHASE_NAMES, durations))


def get_time_vector(phase_durations, sample_rate_hz=100):
  """
  Build the timestamp array for one pitch, plus a phase label per sample.

  Returns (t, phase_at_t) where phase_at_t[i] gives the phase name that
  t[i] falls in. Sample rate defaults to 100Hz to match the planned IMU
  rig sample rate.
  """
  dt = 1.0 / sample_rate_hz
  total_duration = sum(phase_durations.values())
  t = np.arange(0, total_duration, dt)

  phase_at_t = []

  boundaries = np.cumsum([phase_durations[p] for p in PHASE_NAMES])
  for ti in t:
    idx = np.searchsorted(boundaries, ti, side="right")
    idx = min(idx, len(PHASE_NAMES) - 1)
    phase_at_t.append(PHASE_NAMES[idx])

  return t, phase_at_t


def minimum_jerk(t, t0, t1, x0, x1):
  """
  Return the minimum-jerk interpolated value between x0 and x1.

  t is an array of timestamps to evaluate at (values outside [t0, t1] are
  clamped). t0, t1 are the segment's start and end time; x0, x1 are the
  start and end angle values.
  """
  tau = np.clip((t - t0) / (t1 - t0), 0, 1)
  s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5

  return x0 + (x1 - x0) * s


PHASE_BOUNDARY_EVENTS = [
  "start",
  "leg_lift_complete",
  "foot_contact",
  "max_external_rotation",
  "ball_release",
  "decel_complete",
  "finish",
]

ELBOW_FLEXION_DEG = {
  "start": 25,
  "leg_lift_complete": 60,
  "foot_contact": 90,
  "max_external_rotation": 55,
  "ball_release": 41,
  "decel_complete": 48,
  "finish": 45,
}

SHOULDER_ER_DEG = {
  "start": 0,
  "leg_lift_complete": 10,
  "foot_contact": 55,
  "max_external_rotation": 172,
  "ball_release": 10,
  "decel_complete": -15,
  "finish": -10,
}

SHOULDER_ABD_DEG = {
  "start": 80,
  "leg_lift_complete": 85,
  "foot_contact": 96,
  "max_external_rotation": 95,
  "ball_release": 90,
  "decel_complete": 75,
  "finish": 55,
}

SHOULDER_HORIZ_ABD_DEG = {
  "start": -20,
  "leg_lift_complete": -20,
  "foot_contact": -17,
  "max_external_rotation": 17,
  "ball_release": 12,
  "decel_complete": 20,
  "finish": 25,
}


def get_phase_boundary_times(phase_durations, events=PHASE_BOUNDARY_EVENTS):
  """
  Convert phase durations into absolute timestamps for each phase boundary.

  phase_durations is a dict from get_phase_durations(), keyed by PHASE_NAMES.
  events is the list of boundary event names, in order; there is always one
  more boundary than there are phases.

  Returns a dict mapping each event name to its absolute time in seconds.
  """
  durations = [phase_durations[p] for p in PHASE_NAMES]
  boundary_times = [0.0] + list(np.cumsum(durations))

  return dict(zip(events, boundary_times))


def get_joint_angle_trajectory(t, boundary_times, keyframe_deg, events=PHASE_BOUNDARY_EVENTS):
  """
  Build a full angle-vs-time array for one joint channel by minimum-jerk
  interpolating between its keyframe values at each phase boundary.

  t is the timestamp array from get_time_vector(). boundary_times is a dict
  from get_phase_boundary_times(), event name to absolute time in seconds.
  keyframe_deg is one of ELBOW_FLEXION_DEG, SHOULDER_ER_DEG, SHOULDER_ABD_DEG,
  or SHOULDER_HORIZ_ABD_DEG. events is the boundary event names, in order.

  Returns an array the same shape as t, one angle value per sample.
  """
  angles = np.empty_like(t, dtype=float)
  boundary_ts = [boundary_times[e] for e in events]

  for i in range(len(events) - 1):
    t0, t1 = boundary_ts[i], boundary_ts[i + 1]
    x0, x1 = keyframe_deg[events[i]], keyframe_deg[events[i + 1]]
    if i == 0:
      mask = (t >= t0) & (t <= t1)
    else:
      mask = (t > t0) & (t <= t1)
    angles[mask] = minimum_jerk(t[mask], t0, t1, x0, x1)

  return angles