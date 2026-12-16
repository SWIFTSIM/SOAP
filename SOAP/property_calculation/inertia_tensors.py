#! /usr/bin/env python

"""
inertia_tensors.py

Some utility functions to compute inertia tensors for particle spatial
distributions.

We put them in a separate file to facilitate unit testing.
"""

import math
import numpy as np
import unyt

from SOAP.particle_selection.halo_properties import SearchRadiusTooSmallError

# Coordinate column pairs perpendicular to projection axes 0 (x), 1 (y), 2 (z)
_PROJ_COLS = ((1, 2), (2, 0), (0, 1))
# Packing indices for symmetric 3x3 (xx, yy, zz, xy, xz, yz) and 2x2 (xx, yy, xy) tensors
_PACK_IDX_3D = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
_PACK_IDX_2D = ([0, 1, 0], [0, 1, 1])


def _prepare_positions(particle_positions, reduced, axis=None):
    """
    Convert 3D (or projected 2D along `axis`) positions to contiguous float64
    arrays in kpc, optionally computing squared norms and the non-zero mask
    for reduced tensors once across all luminosity bands.
    """
    # Strip unyt overhead once at entry; keep native values for the reduced-tensor
    # centre cut and convert once to kpc for consistent tensor units.
    pos_raw = np.asarray(particle_positions.value, dtype=np.float64)
    pos_kpc = np.asarray(particle_positions.to_value("kpc"), dtype=np.float64)
    if axis is not None:
        if axis not in (0, 1, 2):
            raise AttributeError(f"Invalid axis: {axis}!")
        cols = _PROJ_COLS[axis]
        pos_raw = np.ascontiguousarray(pos_raw[:, cols])
        pos_kpc = np.ascontiguousarray(pos_kpc[:, cols])
    if reduced:
        # Remove particles at the centre to avoid division by zero in 1/r^2
        mask = np.einsum("ij,ij->i", pos_raw, pos_raw) > 1e-8
        pos_kpc = pos_kpc[mask]
        norm_kpc = np.einsum("ij,ij->i", pos_kpc, pos_kpc)
        return pos_kpc, norm_kpc, mask
    return pos_kpc, None, None


def _weighted_inertia_tensor_core(
    w,
    pos_kpc,
    norm_kpc,
    R_kpc,
    search_radius_kpc,
    reduced,
    max_iterations,
    min_particles,
    ndim,
):
    """
    Pure-NumPy BLAS dgemm core for 3D (ndim=3) and 2D (ndim=2) iterative or
    non-iterative weighted inertia tensors.
    """
    # Check we have at least "min_particles" particles
    if w.shape[0] < min_particles:
        return None

    # Pre-divide weights by r^2 once when computing the reduced inertia tensor
    w_red = (w / norm_kpc) if reduced else w
    pack_r, pack_c = _PACK_IDX_3D if ndim == 3 else _PACK_IDX_2D

    # Set stopping criteria and start from an initial sphere / circle
    tol = 0.0001
    q = 1000.0
    eig_val = np.ones(ndim, dtype=np.float64)
    eig_vec = np.eye(ndim, dtype=np.float64)
    tensor = np.zeros((ndim, ndim), dtype=np.float64)

    for i_iter in range(max_iterations):
        if i_iter > 0:
            # Calculate axis ratios from the previous iteration's eigenvalues
            old_q = q
            if ndim == 3:
                if not (eig_val[2] > 0.0 and eig_val[1] > 0.0 and eig_val[0] >= 0.0):
                    break
                q = math.sqrt(eig_val[1] / eig_val[2])
                s = math.sqrt(eig_val[0] / eig_val[2])
                p_ratio = math.sqrt(eig_val[0] / eig_val[1])
            else:
                if not (eig_val[1] > 0.0 and eig_val[0] >= 0.0):
                    break
                q = math.sqrt(eig_val[0] / eig_val[1])

            # Break if axis ratio has converged (or collapsed to a degenerate shape)
            if q == 0.0 or abs((old_q - q) / q) < tol:
                break

            # Constant-volume ellipsoid (3D) or constant-area ellipse (2D) semi-axes
            if ndim == 3:
                ax = np.array(
                    [
                        R_kpc * math.cbrt(s * p_ratio),
                        R_kpc * math.cbrt(q / p_ratio),
                        R_kpc / math.cbrt(q * s),
                    ],
                    dtype=np.float64,
                )
            else:
                sq = math.sqrt(q)
                ax = np.array([R_kpc * sq, R_kpc / sq], dtype=np.float64)

            # Fold 1/axis into the rotation matrix so projection is a single BLAS matmul
            proj = pos_kpc @ (eig_vec / ax[None, :])
            inside = np.einsum("ij,ij->i", proj, proj) <= 1.0
        else:
            # First iteration uses the initial sphere / circle of radius R_kpc
            r2 = (
                norm_kpc
                if norm_kpc is not None
                else np.einsum("ij,ij->i", pos_kpc, pos_kpc)
            )
            inside = r2 <= R_kpc * R_kpc

            # Skip calculation if fewer than "min_particles" lie inside the initial sphere/circle
            if int(np.count_nonzero(inside)) < min_particles:
                return None

            # Check if we have exceeded the search radius (unused for bound-only subhalo/projected calls)
            if (search_radius_kpc is not None) and (R_kpc > search_radius_kpc):
                raise SearchRadiusTooSmallError(
                    "Inertia tensor required more particles"
                )

        # Guard against zero total weight inside the current ellipsoid
        w_sum = float(w[inside].sum())
        if w_sum == 0.0:
            tensor.fill(0.0)
            break

        # Compute I_{ij} = sum(w_eff * x_i * x_j) via BLAS dgemm on inside particles only,
        # avoiding full (N, ndim, ndim) intermediate allocations.
        pos_in = pos_kpc[inside]
        weff_in = w_red[inside] / w_sum
        tensor = (pos_in * weff_in[:, None]).T @ pos_in
        if max_iterations == 1:
            break

        # Diagonalise tensor for the next iteration; abs() guards tiny negative round-off
        eig_val, eig_vec = np.linalg.eigh(tensor)
        eig_val = np.abs(eig_val)

    return tensor[pack_r, pack_c]


def _batched_noniter_lum_tensors(
    lum, pos_kpc, norm_kpc, R_kpc, search_radius_kpc, reduced, min_particles, ndim
):
    """
    Single BLAS dgemm fast path for non-iterative multi-band luminosity-weighted
    inertia tensors (all bands share the same initial sphere/circle mask).
    """
    # Select particles inside the initial sphere / circle once for all bands
    r2 = norm_kpc if norm_kpc is not None else np.einsum("ij,ij->i", pos_kpc, pos_kpc)
    inside = r2 <= R_kpc * R_kpc
    if int(np.count_nonzero(inside)) < min_particles:
        return None
    if (search_radius_kpc is not None) and (R_kpc > search_radius_kpc):
        raise SearchRadiusTooSmallError("Inertia tensor required more particles")

    pos_in = pos_kpc[inside]
    lum_in = lum[inside]
    lum_sum = lum_in.sum(axis=0)

    # Build the unique symmetric outer-product components per particle once:
    # (xx, yy, zz, xy, xz, yz) in 3D or (xx, yy, xy) in 2D.
    if ndim == 3:
        P = np.column_stack(
            (
                pos_in[:, 0] * pos_in[:, 0],
                pos_in[:, 1] * pos_in[:, 1],
                pos_in[:, 2] * pos_in[:, 2],
                pos_in[:, 0] * pos_in[:, 1],
                pos_in[:, 0] * pos_in[:, 2],
                pos_in[:, 1] * pos_in[:, 2],
            )
        )
    else:
        P = np.column_stack(
            (
                pos_in[:, 0] * pos_in[:, 0],
                pos_in[:, 1] * pos_in[:, 1],
                pos_in[:, 0] * pos_in[:, 1],
            )
        )
    if reduced:
        P /= norm_kpc[inside, None]

    # Accumulate all luminosity bands simultaneously in one BLAS matrix multiply
    tensors = lum_in.T @ P
    nonzero = lum_sum != 0.0
    tensors[nonzero] /= lum_sum[nonzero, None]
    tensors[~nonzero] = 0.0
    return tensors.ravel().astype(np.float32)


def get_weighted_inertia_tensor(
    particle_weights,
    particle_positions,
    sphere_radius,
    search_radius=None,
    reduced=False,
    max_iterations=20,
    min_particles=20,
):
    """
    Get the inertia tensor of the given particle distribution weighted by a given
    quantity. Computed as:
    I_{ij} = w*x_i*x_j / Wtot.

    Parameters:
     - particle_weights: unyt.unyt_array
       Weight given to each particle.
     - particle_positions: unyt.unyt_array
       Positions of the particles.
     - sphere_radius: unyt.unyt_quantity
       Use all particles within a sphere of this size for the calculation
     - search_radius: unyt.unyt_quantity
       Radius of the region of the simulation for which we have particle data
       This function throws a SearchRadiusTooSmallError if we need particles outside
       of this region.
     - reduced: bool
       Whether to calculate the reduced inertia tensor
     - max_iterations: int
       The maximum number of iterations to repeat the inertia tensor calculation
     - min_particles: int
       The number of particles required within the initial sphere. The inertia tensor
       is not computed if this threshold is not met.

    Returns a flattened representation of the weighted inertia tensor, with the
    first 3 entries corresponding to the diagonal terms and the rest to the
    off-diagonal terms.
    """
    if particle_weights.shape[0] < min_particles:
        return None

    reg = particle_positions.units.registry
    pos_kpc, norm_kpc, mask = _prepare_positions(particle_positions, reduced)
    w = np.asarray(particle_weights.value, dtype=np.float64)
    if mask is not None:
        w = w[mask]

    out = _weighted_inertia_tensor_core(
        w,
        pos_kpc,
        norm_kpc,
        float(sphere_radius.to_value("kpc")),
        float(search_radius.to_value("kpc")) if search_radius is not None else None,
        reduced,
        max_iterations,
        min_particles,
        ndim=3,
    )
    if out is None:
        return None
    out_units = unyt.Unit("dimensionless" if reduced else "kpc**2", registry=reg)
    return unyt.unyt_array(out, units=out_units, registry=reg)


def get_inertia_tensor_mass_weighted(
    particle_masses,
    particle_positions,
    sphere_radius,
    search_radius=None,
    reduced=False,
    max_iterations=20,
    min_particles=20,
):
    """
    Get the mass-weighted inertia tensors of the given particle distribution
    in each of the available luminosity bands. Computed as:
    I_{ij} = M * x_i * x_j / Mtot.

    This function calls get_weighted_inertia_tensor and weights particles by
    their mass. See get_weighted_inertia_tensor for
    input parameters.

    Returns a flattened representation of the mass-weighted inertia tensor, with the
    first 3 entries corresponding to the diagonal terms and the rest to the
    off-diagonal terms.
    """
    return get_weighted_inertia_tensor(
        particle_masses,
        particle_positions,
        sphere_radius,
        search_radius,
        reduced,
        max_iterations,
        min_particles,
    )


def get_inertia_tensor_luminosity_weighted(
    particle_luminosities,
    particle_positions,
    sphere_radius,
    search_radius=None,
    reduced=False,
    max_iterations=20,
    min_particles=20,
):
    """
    Get the luminosity-weighted inertia tensors of the given particle distribution
    in each of the available luminosity bands. Computed as:
    I_{ij} = Li * x_i * x_j / Ltot.

    This function calls get_weighted_inertia_tensor and weights particles by
    their luminosity in a given band. See get_weighted_inertia_tensor for
    input parameters.

    Returns an array of concatenated flattened luminosity-weighted inertia tensors,
    with each 6 consecutive  entries corresponding to 3 diagonal and 3 off-diagonal terms
    in a given band.
    """
    if particle_luminosities.shape[0] < min_particles:
        return None

    reg = particle_positions.units.registry
    out_units = unyt.Unit("dimensionless" if reduced else "kpc**2", registry=reg)
    pos_kpc, norm_kpc, mask = _prepare_positions(particle_positions, reduced)
    if pos_kpc.shape[0] < min_particles:
        return None
    lum = np.asarray(particle_luminosities.value, dtype=np.float64)
    if mask is not None:
        lum = lum[mask]

    R_kpc = float(sphere_radius.to_value("kpc"))
    search_radius_kpc = (
        float(search_radius.to_value("kpc")) if search_radius is not None else None
    )

    if max_iterations == 1:
        out = _batched_noniter_lum_tensors(
            lum,
            pos_kpc,
            norm_kpc,
            R_kpc,
            search_radius_kpc,
            reduced,
            min_particles,
            ndim=3,
        )
        if out is None:
            return None
        return unyt.unyt_array(out, dtype=np.float32, units=out_units, registry=reg)

    n_bands = lum.shape[1]
    out = np.zeros(6 * n_bands, dtype=np.float32)
    for i_band in range(n_bands):
        band_tensor = _weighted_inertia_tensor_core(
            lum[:, i_band],
            pos_kpc,
            norm_kpc,
            R_kpc,
            search_radius_kpc,
            reduced,
            max_iterations,
            min_particles,
            ndim=3,
        )
        if band_tensor is None:
            return None
        out[6 * i_band : 6 * (i_band + 1)] = band_tensor
    return unyt.unyt_array(out, dtype=np.float32, units=out_units, registry=reg)


def get_weighted_projected_inertia_tensor(
    particle_weights,
    particle_positions,
    axis,
    radius,
    reduced=False,
    max_iterations=20,
    min_particles=20,
):
    """
    Takes in the particle distribution, projects it along a given axis, and
    calculates the 2D inertia tensor of the projected particle distribution.

    Unlike get_inertia_tensor, we don't need to check if we have exceeded the search radius. This
    is because all the bound particles are passed to this function.

    Parameters:
     - particle_weights: unyt.unyt_array
       Weight given to each particle.
     - particle_positions: unyt.unyt_array
       Positions of the particles.
     - axis: 0, 1, 2
       Projection axis. Only the coordinates perpendicular to this axis are
       taken into account.
     - radius: unyt.unyt_quantity
       Exclude particles outside this radius for the inertia tensor calculation
     - reduced: bool
       Whether to calculate the reduced inertia tensor
     - max_iterations: int
       The maximum number of iterations to repeat the inertia tensor calculation
     - min_particles: int
       The number of particles required within the initial circle. The inertia tensor
       is not computed if this threshold is not met.

    Returns the inertia tensor.
    """
    if particle_weights.shape[0] < min_particles:
        return None

    reg = particle_positions.units.registry
    pos_kpc, norm_kpc, mask = _prepare_positions(particle_positions, reduced, axis=axis)
    w = np.asarray(particle_weights.value, dtype=np.float64)
    if mask is not None:
        w = w[mask]

    out = _weighted_inertia_tensor_core(
        w,
        pos_kpc,
        norm_kpc,
        float(radius.to_value("kpc")),
        None,
        reduced,
        max_iterations,
        min_particles,
        ndim=2,
    )
    if out is None:
        return None
    out_units = unyt.Unit("dimensionless" if reduced else "kpc**2", registry=reg)
    return unyt.unyt_array(out, units=out_units, registry=reg)


def get_projected_inertia_tensor_mass_weighted(
    particle_masses,
    particle_positions,
    axis,
    radius,
    reduced=False,
    max_iterations=20,
    min_particles=20,
):
    """
    Takes in the particle distribution projected along a given axis, and
    calculates the inertia tensor using the projected values.

    This function calls get_weighted_projected_inertia_tensor and weights
    particles by their mass. See get_weighted_projected_inertia_tensor for
    input parameters.

    Returns a flattened representation of the mass-weighted inertia tensor, with the
    first 2 entries corresponding to the diagonal terms and the rest to the
    off-diagonal terms.
    """
    return get_weighted_projected_inertia_tensor(
        particle_masses,
        particle_positions,
        axis,
        radius,
        reduced,
        max_iterations,
        min_particles,
    )


def get_projected_inertia_tensor_luminosity_weighted(
    particle_luminosities,
    particle_positions,
    axis,
    radius,
    reduced=False,
    max_iterations=20,
    min_particles=20,
):
    """
    Takes in the particle distribution projected along a given axis, and
    calculates the luminosity-weighted inertia tensor using the projected values.

    This function calls get_weighted_projected_inertia_tensor and weights
    particles by their luminosity in a given band. See
    get_weighted_projected_inertia_tensor for input parameters.

    Returns an array of concatenated flattened luminosity-weighted inertia tensors,
    with each 3 consecutive  entries corresponding to 2 diagonal and 1 off-diagonal terms
    in a given band.
    """
    if particle_luminosities.shape[0] < min_particles:
        return None

    reg = particle_positions.units.registry
    out_units = unyt.Unit("dimensionless" if reduced else "kpc**2", registry=reg)
    pos_kpc, norm_kpc, mask = _prepare_positions(particle_positions, reduced, axis=axis)
    if pos_kpc.shape[0] < min_particles:
        return None
    lum = np.asarray(particle_luminosities.value, dtype=np.float64)
    if mask is not None:
        lum = lum[mask]

    R_kpc = float(radius.to_value("kpc"))
    if max_iterations == 1:
        out = _batched_noniter_lum_tensors(
            lum, pos_kpc, norm_kpc, R_kpc, None, reduced, min_particles, ndim=2
        )
        if out is None:
            return None
        return unyt.unyt_array(out, dtype=np.float32, units=out_units, registry=reg)

    n_bands = lum.shape[1]
    out = np.zeros(3 * n_bands, dtype=np.float32)
    for i_band in range(n_bands):
        band_tensor = _weighted_inertia_tensor_core(
            lum[:, i_band],
            pos_kpc,
            norm_kpc,
            R_kpc,
            None,
            reduced,
            max_iterations,
            min_particles,
            ndim=2,
        )
        if band_tensor is None:
            return None
        out[3 * i_band : 3 * (i_band + 1)] = band_tensor
    return unyt.unyt_array(out, dtype=np.float32, units=out_units, registry=reg)


if __name__ == "__main__":
    """
    Standalone version.
    """
    pass
