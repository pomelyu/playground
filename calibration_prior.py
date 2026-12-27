"""Isotropic Gaussian pose prior in rotation-vector and vehicle translation coordinates."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class GaussianPrior:
    rotation_deg: float = .3
    translation_m: float = .05
    weight: float = 1.

    def __post_init__(self):
        if (not np.isfinite([self.rotation_deg, self.translation_m, self.weight]).all()
                or self.rotation_deg <= 0 or self.translation_m <= 0 or self.weight < 0):
            raise ValueError("Prior sigmas must be positive and weight nonnegative, all finite")

    def get_precision(self):
        return self.weight / np.square([np.radians(self.rotation_deg)] * 3 + [self.translation_m] * 3)

    def compute_offset(self, pose, reference):
        rotation = Rotation.from_matrix(pose[:3, :3] @ reference[:3, :3].T)
        return np.r_[rotation.as_rotvec(), pose[:3, 3] - reference[:3, 3]]

    def compute_residuals(self, pose, reference):
        return np.sqrt(self.get_precision()) * self.compute_offset(pose, reference)

    def add_to_system(self, information, gradient, pose, reference, scale):
        # For isotropic rotation noise the log-map gradient is the rotation
        # vector itself. Use the local small-angle curvature for the step.
        precision = self.get_precision() * scale
        information += np.diag(precision)
        gradient += precision * self.compute_offset(pose, reference)
