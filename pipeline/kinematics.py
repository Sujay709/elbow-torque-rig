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
  Gets phase durations (sec) for one pitch.

  scale_factor: speeds up or slows down the whole pitch (1.1 = 10% slower pitcher,
  0.9 = faster) but keeps the phases proportional to each other. This is the main
  reason the fake dataset should actually generalize; if every pitch is the exact
  same length the model just learns that one timing pattern instead of the actual
  kinematics.

  jitter: adds random noise per phase on top of the scale so phases don't all
  stretch by the same exact ratio (real pitches aren't that clean). Doesn't force
  the total back to a fixed number after jittering, total pitch time is allowed
  to drift a bit too, which is more realistic anyway.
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
  Builds the timestamp array for one pitch, plus a phase label per sample.

  Returns (t, phase_at_t) where phase_at_t[i] tells you which phase sample
  t[i] falls in. Sample rate defaults to 100Hz since that's what the real
  IMU rig will run at.
  """
  dt = 1.0 / sample_rate_hz
  total_duration = sum(phase_durations.values())
  t = np.arange(0, total_duration, dt)

  phase_at_t = []

  boundries = np.cumsum([phase_durations[p] for p in PHASE_NAMES])
  for ti in t:
    idx = np.searchsorted(boundries, ti, side="right")
    idx = min(idx, len(PHASE_NAMES) - 1)
    phase_at_t.append(PHASE_NAMES[idx])

  return t, phase_at_t

def minimum_jerk(t, t0, t1, x0, x1):
  """
  Returns the minimum-jerk interpolated value between x0 and x1.

  t: array of timestamps to evaluate at (can include times outside [t0, t1],
  those get clamped, see below).
  t0, t1: start and end time of this segment.
  x0, x1: start and end value (an angle, in our case).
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
  "decel_complete": 95,
  "finish": 110,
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

def get_phase_boundary_times(phase_durations, events=PHASE_BOUNDARY_EVENTS):
  """
  Converts phase durations into absolute timestamps for each phase boundary.

  phase_durations: dict from get_phase_durations(), keyed by PHASE_NAMES.
  events: the 7 boundary event names, in order. len(events) is always
  len(PHASE_NAMES) + 1 since there's one more boundary than there are phases
  (a fence has one more post than it has sections).

  Returns a dict mapping each event name to its absolute time in seconds,
  e.g. {"start": 0.0, "leg_lift_complete": 1.02, "foot_contact": 1.35, ...}
  """

  durations = [phase_durations[p] for p in PHASE_NAMES]
  boundary_times = [0.0] + list(np.cumsum(durations))

  return dict(zip(events, boundary_times))

SHOULDER_ABD_DEG = {
  "start": 80,
  "leg_lift_complete": 85,
  "foot_contact": 96,
  "max_external_rotation": 95,
  "ball_release": 90,
  "decel_complete": 70,
  "finish": 40,
}

SHOULDER_HORIZ_ABD_DEG = {
  "start": -20,
  "leg_lift_complete": -20,
  "foot_contact": -17,
  "max_external_rotation": 15,
  "ball_release": 12,
  "decel_complete": -10,
  "finish": -20,
}

def get_joint_angle_trajectory(t, boundary_times, keyframe_deg, events=PHASE_BOUNDARY_EVENTS):
  """
  Builds a full angle-vs-time array for one joint channel by minimum-jerk
  interpolating between its keyframe values at each phase boundary.

  t: timestamp array from get_time_vector().
  boundary_times: dict from get_phase_boundary_times(), event name -> abs time (s).
  keyframe_deg: dict of event name -> angle (deg), e.g. ELBOW_FLEXION_DEG,
  SHOULDER_ER_DEG, SHOULDER_ABD_DEG, or SHOULDER_HORIZ_ABD_DEG. This is what
  makes the function generic, swap in any of the four dicts and it works
  the same way.
  events: the 7 boundary event names, in order, same as PHASE_BOUNDARY_EVENTS.

  Returns an array the same shape as t, one angle value per sample.
  """
  angles = np.empty_like(t, dtype=float)
  boundary_ts = [boundary_times[e] for e in events]

  for i in range(len(events) - 1):
    t0, t1 = boundary_ts[i], boundary_ts[i + 1]
    x0, x1 = keyframe_deg[events[i], keyframe_deg[events[i + 1]]]
    if i == 0:
      mask = (t >= t0) & (t <= t1)
    else:
      mask = (t > t0) & (t <= t1)
    angles[mask] = minimum_jerk(t[mask], t0, t1, x0, x1)
  
  return angles