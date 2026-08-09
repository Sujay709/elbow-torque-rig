import numpy as np

def reconstruct_upper_arm_vector(clinical_abduction_deg, clinical_horiz_abd_add_deg):
  """
  Reconstruct the 3D unit vector of the upper arm (shoulder to elbow) in the
  trunk-fixed frame R2, given clinical-convention shoulder abduction and
  horizontal abduction/adduction angles, per Feltner & Dapena 1986 / Zheng
  et al. 2004.

  R2 basis convention (Zheng et al. 2004): X2 = lateral, toward the throwing
  shoulder. Y2 = anterior. Z2 = superior. Right-handed (X2 x Y2 = Z2).

  clinical_abduction_deg: shoulder abduction, clinical convention
    (0 = arm at side, 90 = arm straight out laterally, 180 = overhead)
  clinical_horiz_abd_add_deg: shoulder horizontal abd/add, clinical
      convention (0 = arm straight out laterally, negative = behind the
      body/abducted, positive = swung across the front/adducted)

  Returns a (3,) unit numpy array [x, y, z] in the R2 frame.
  """
  psi = np.radians(clinical_abduction_deg - 90.0)
  beta = np.radians(clinical_horiz_abd_add_deg)

  tan_psi = np.tan(psi)
  tan_beta = np.tan(beta)

  x = 1.0 / np.sqrt(1.0 + tan_psi**2 + tan_beta**2)
  z = x * tan_psi
  y = x * tan_beta

  v1 = np.array([x, y, z])

  return v1 / np.linalg.norm(v1)

def rodrigues_rotation(v, axis, angle_rad):
  """
  Rotate a vector v around a given axis by angle_rad, using Rodrigues'
  rotation formula. This is the general "spin this arrow around that
  rod by this many degrees" operation.

  v: the (3,) vector being rotated
  axis: the (3,) unit vector to rotate around (must already be unit length)
  angle_rad: rotation angle in radians (right-hand rule: point your right
  thumb along axis, fingers curl in the positive rotation direction)

  Returns the rotated (3,) vector.
  """
  term1 = v * np.cos(angle_rad)
  term2 = np.cross(axis, v) * np.sin(angle_rad)
  term3 = axis * np.dot(axis, v) * (1 - np.cos(angle_rad))
  return term1 + term2 + term3

def reconstruct_forearm_vector(v1, raw_shoulder_er_deg, clinical_elbow_flexion_deg):
  """
  Reconstruct the 3D unit vector of the forearm (elbow to wrist) in the
  trunk-fixed frame R2, given the upper arm vector V1, the shoulder external
  rotation angle, and the clinical-convention elbow flexion angle, per
  Feltner & Dapena 1986 / Zheng et al. 2004.

  Definitions (Feltner & Dapena 1986, via ASMI methodology summary):
    - Elbow flexion (theta) is the angle between V2 (forearm) and the
      REVERSED upper arm vector (-V1).
    - External rotation (gamma) is the angle, measured in the plane
      perpendicular to V1, between the projection of Z2 (trunk's superior
      axis) onto that plane, and the projection of V2 onto that same plane.

  v1: (3,) unit vector, upper arm direction, from reconstruct_upper_arm_vector()
  raw_shoulder_er_deg: shoulder external rotation, Feltner-Dapena raw convention
      (this project's SHOULDER_ER_DEG values are stored in this same convention
      already, no offset conversion needed, unlike abduction)
  clinical_elbow_flexion_deg: elbow flexion, clinical convention
      (0 = fully straight, larger = more bent)

  Returns a (3,) unit numpy array [x, y, z] in the R2 frame.
  """
  
  z2 = np.array([0, 0, 1.0])
  z2_along_v1 = np.dot(z2, v1) * v1
  z2_perp = z2 - z2_along_v1
  v5_hat = z2_perp / np.linalg.norm(z2_perp)
  
  gamma = np.radians(raw_shoulder_er_deg)
  v6_hat = rodrigues_rotation(v5_hat, v1, gamma)

  theta = np.radians(180.0 -clinical_elbow_flexion_deg)
  v2 = np.cos(theta) * (-v1) + np.sin(theta) * v6_hat

  return v2 / np.linalg.norm(v2)
