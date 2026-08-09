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


def get_segment_index(t, boundary_ts):
  """
  Figure out which segment each timestamp in t falls into, given a sorted
  array of boundary timestamps (n_segments + 1 of them, start through end).

  Convention: a sample sitting exactly on an interior boundary belongs to
  the segment that ENDS there, not the one that starts there. t=0 belongs
  to the first segment. This is the single source of truth for segment
  membership -- both phase labeling and interpolation use this, so they
  can't disagree with each other about where a boundary sample belongs.
  """
  idx = np.searchsorted(boundary_ts, t, side="left") - 1
  return np.clip(idx, 0, len(boundary_ts) - 2)


def get_time_vector(phase_durations, sample_rate_hz=100):
  """
  Build the timestamp array for one pitch, plus a phase label per sample.

  Returns (t, phase_at_t) where phase_at_t[i] gives the phase name that
  t[i] falls in. Sample rate defaults to 100Hz to match the planned IMU
  rig sample rate.
  """
  dt = 1.0 / sample_rate_hz
  total_duration = sum(phase_durations.values())


  n_samples = round(total_duration / dt) + 1
  t = np.linspace(0, total_duration, n_samples)

  boundary_ts = np.array([0.0] + list(np.cumsum([phase_durations[p] for p in PHASE_NAMES])))
  seg_idx = get_segment_index(t, boundary_ts)
  phase_at_t = [PHASE_NAMES[i] for i in seg_idx]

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


def minimum_jerk_velocity(t, t0, t1, x0, x1):
  """
  Exact angular velocity (deg/s) of the minimum_jerk trajectory above.

  This is the analytic derivative with respect to t, not a finite
  difference, so it has no numerical noise even over very short segments
  like arm_acceleration's ~5-sample window. Velocity is exactly zero at t0
  and t1 by construction, and clamped to zero outside [t0, t1] to match
  minimum_jerk's own clamped behavior.
  """
  tau = np.clip((t - t0) / (t1 - t0), 0, 1)
  in_range = (t >= t0) & (t <= t1)
  ds_dtau = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
  dx_dt = (x1 - x0) * ds_dtau / (t1 - t0)

  return np.where(in_range, dx_dt, 0.0)


def minimum_jerk_acceleration(t, t0, t1, x0, x1):
  """
  Exact angular acceleration (deg/s^2) of the minimum_jerk trajectory above.

  Same reasoning as minimum_jerk_velocity: analytic second derivative, no
  finite-difference noise, zero at both endpoints by construction.
  """
  tau = np.clip((t - t0) / (t1 - t0), 0, 1)
  in_range = (t >= t0) & (t <= t1)
  d2s_dtau2 = 60 * tau - 180 * tau**2 + 120 * tau**3
  d2x_dt2 = (x1 - x0) * d2s_dtau2 / (t1 - t0)**2

  return np.where(in_range, d2x_dt2, 0.0)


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


def _interpolate_channel(t, boundary_times, keyframe_deg, events, fn):
  """
  Shared segment loop behind get_joint_angle_trajectory,
  get_joint_angular_velocity, and get_joint_angular_acceleration.

  fn is one of minimum_jerk, minimum_jerk_velocity, or
  minimum_jerk_acceleration -- whichever quantity we're building. Segment
  membership comes from get_segment_index, the same function get_time_vector
  uses, so phase labels and interpolation always agree on boundary samples.
  """
  boundary_ts = np.array([boundary_times[e] for e in events])
  seg_idx = get_segment_index(t, boundary_ts)
  out = np.empty_like(t, dtype=float)

  for i in range(len(events) - 1):
    mask = seg_idx == i
    t0, t1 = boundary_ts[i], boundary_ts[i + 1]
    x0, x1 = keyframe_deg[events[i]], keyframe_deg[events[i + 1]]
    out[mask] = fn(t[mask], t0, t1, x0, x1)

  return out


def get_joint_angle_trajectory(t, boundary_times, keyframe_deg, events=PHASE_BOUNDARY_EVENTS):
  """
  Build a full angle-vs-time array (deg) for one joint channel by
  minimum-jerk interpolating between its keyframe values at each phase
  boundary.

  t is the timestamp array from get_time_vector(). boundary_times is a dict
  from get_phase_boundary_times(), event name to absolute time in seconds.
  keyframe_deg is one of ELBOW_FLEXION_DEG, SHOULDER_ER_DEG, SHOULDER_ABD_DEG,
  or SHOULDER_HORIZ_ABD_DEG. events is the boundary event names, in order.

  Returns an array the same shape as t, one angle value per sample.
  """
  return _interpolate_channel(t, boundary_times, keyframe_deg, events, minimum_jerk)


def get_joint_angular_velocity(t, boundary_times, keyframe_deg, events=PHASE_BOUNDARY_EVENTS):
  """
  Build a full angular-velocity-vs-time array (deg/s) for one joint channel.

  Uses the exact analytic derivative of the minimum-jerk interpolation
  rather than finite-differencing the sampled trajectory, so it stays
  accurate even across short segments like arm_acceleration. Same
  arguments and shape as get_joint_angle_trajectory.
  """
  return _interpolate_channel(t, boundary_times, keyframe_deg, events, minimum_jerk_velocity)


def get_joint_angular_acceleration(t, boundary_times, keyframe_deg, events=PHASE_BOUNDARY_EVENTS):
  """
  Build a full angular-acceleration-vs-time array (deg/s^2) for one joint
  channel.

  Uses the exact analytic second derivative of the minimum-jerk
  interpolation, no finite-difference noise. Same arguments and shape as
  get_joint_angle_trajectory.
  """
  return _interpolate_channel(t, boundary_times, keyframe_deg, events, minimum_jerk_acceleration)