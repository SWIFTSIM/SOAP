import numpy as np
import pytest
import unyt

from SOAP.particle_selection.halo_properties import SearchRadiusTooSmallError
from SOAP.property_calculation.inertia_tensors import (
    get_weighted_inertia_tensor,
    get_inertia_tensor_luminosity_weighted,
    get_weighted_projected_inertia_tensor,
    get_projected_inertia_tensor_luminosity_weighted,
)


def _reference_3d_inertia(
    weights,
    positions,
    sphere_radius,
    reduced=False,
    max_iterations=20,
    min_particles=20,
):
    if weights.shape[0] < min_particles:
        return None
    if reduced:
        norm = np.linalg.norm(positions, axis=1) ** 2
        mask = np.logical_not(np.isclose(norm, 0))
        norm = norm[mask]
        weights = weights[mask]
        positions = positions[mask]
    tol = 0.0001
    q = 1000
    R = sphere_radius.to("kpc")
    positions = positions.to("kpc")
    eig_val = [1, 1, 1]
    eig_vec = np.eye(3)
    for i_iter in range(max_iterations):
        old_q = q
        q = np.sqrt(eig_val[1] / eig_val[2])
        s = np.sqrt(eig_val[0] / eig_val[2])
        p = np.sqrt(eig_val[0] / eig_val[1])
        if abs((old_q - q) / q) < tol:
            break
        axis = R * np.array([np.cbrt(s * p), np.cbrt(q / p), 1 / np.cbrt(q * s)])
        pr = np.dot(positions, eig_vec) / axis
        r = np.linalg.norm(pr, axis=1)
        if i_iter == 0 and np.sum(r <= 1) < min_particles:
            return None
        w = weights / np.sum(weights[r <= 1])
        w[r > 1] = 0
        tensor = w[:, None, None] * positions[:, :, None] * positions[:, None, :]
        if reduced:
            tensor /= norm[:, None, None]
        tensor = tensor.sum(axis=0)
        eig_val, eig_vec = np.linalg.eigh(tensor.value)
        eig_val = np.abs(eig_val)
    return np.concatenate([np.diag(tensor), tensor[np.triu_indices(3, 1)]])


def _reference_2d_inertia(
    weights, positions, axis, radius, reduced=False, max_iterations=20, min_particles=20
):
    if weights.shape[0] < min_particles:
        return None
    cols = {0: [1, 2], 1: [2, 0], 2: [0, 1]}[axis]
    proj = positions[:, cols]
    if reduced:
        norm = np.linalg.norm(proj, axis=1) ** 2
        mask = np.logical_not(np.isclose(norm, 0))
        norm = norm[mask]
        weights = weights[mask]
        proj = proj[mask]
    tol = 0.0001
    q = 1000
    R = radius.to("kpc")
    proj = proj.to("kpc")
    eig_val = [1, 1]
    eig_vec = np.eye(2)
    for i_iter in range(max_iterations):
        old_q = q
        q = np.sqrt(eig_val[0] / eig_val[1])
        if abs((old_q - q) / q) < tol:
            break
        ax = R * np.array([np.sqrt(q), 1 / np.sqrt(q)])
        pr = np.dot(proj, eig_vec) / ax
        r = np.linalg.norm(pr, axis=1)
        if i_iter == 0 and np.sum(r <= 1) < min_particles:
            return None
        w = weights / np.sum(weights[r <= 1])
        w[r > 1] = 0
        tensor = w[:, None, None] * proj[:, :, None] * proj[:, None, :]
        if reduced:
            tensor /= norm[:, None, None]
        tensor = tensor.sum(axis=0)
        eig_val, eig_vec = np.linalg.eigh(tensor.value)
        eig_val = np.abs(eig_val)
    return np.concatenate([np.diag(tensor), [tensor[(0, 1)]]])


@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("max_iterations", [1, 20])
def test_3d_inertia_matches_reference(reduced, max_iterations):
    rng = np.random.default_rng(123)
    N = 500
    pos = rng.normal(0.0, 0.03, size=(N, 3))
    pos[:, 1] *= 0.7
    pos[:, 2] *= 0.45
    pos[0] = 0.0  # origin particle to test reduced masking
    pos = unyt.unyt_array(pos, units="Mpc")
    mass = unyt.unyt_array(rng.uniform(0.5, 2.0, size=N), units="Msun")
    R = unyt.unyt_quantity(60.0, units="kpc")

    res = get_weighted_inertia_tensor(
        mass, pos, R, reduced=reduced, max_iterations=max_iterations
    )
    ref = _reference_3d_inertia(
        mass, pos, R, reduced=reduced, max_iterations=max_iterations
    )
    target_unit = "dimensionless" if reduced else "kpc**2"
    np.testing.assert_allclose(
        res.to_value(target_unit), ref.to_value(target_unit), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("max_iterations", [1, 20])
def test_3d_luminosity_inertia_matches_reference(reduced, max_iterations):
    rng = np.random.default_rng(456)
    N = 400
    pos = rng.normal(0.0, 25.0, size=(N, 3))
    pos[:, 1] *= 0.65
    pos[:, 2] *= 0.4
    pos = unyt.unyt_array(pos, units="kpc")
    lum = unyt.unyt_array(rng.uniform(0.1, 10.0, size=(N, 9)), units="dimensionless")
    R = unyt.unyt_quantity(50.0, units="kpc")

    res = get_inertia_tensor_luminosity_weighted(
        lum, pos, R, reduced=reduced, max_iterations=max_iterations
    )
    target_unit = "dimensionless" if reduced else "kpc**2"
    assert res.dtype == np.float32
    assert res.shape == (54,)
    for b in range(9):
        ref = _reference_3d_inertia(
            lum[:, b], pos, R, reduced=reduced, max_iterations=max_iterations
        )
        np.testing.assert_allclose(
            res.to_value(target_unit)[6 * b : 6 * (b + 1)],
            ref.to_value(target_unit),
            rtol=1e-6,
            atol=1e-6,
        )


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("max_iterations", [1, 20])
def test_2d_projected_inertia_matches_reference(axis, reduced, max_iterations):
    rng = np.random.default_rng(789 + axis)
    N = 400
    pos = rng.normal(0.0, 0.025, size=(N, 3))
    pos[:, 1] *= 0.6
    pos[:, 2] *= 0.5
    pos = unyt.unyt_array(pos, units="Mpc")
    mass = unyt.unyt_array(rng.uniform(0.5, 1.5, size=N), units="Msun")
    lum = unyt.unyt_array(rng.uniform(0.1, 10.0, size=(N, 9)), units="dimensionless")
    R = unyt.unyt_quantity(50.0, units="kpc")
    target_unit = "dimensionless" if reduced else "kpc**2"

    res = get_weighted_projected_inertia_tensor(
        mass, pos, axis, R, reduced=reduced, max_iterations=max_iterations
    )
    ref = _reference_2d_inertia(
        mass, pos, axis, R, reduced=reduced, max_iterations=max_iterations
    )
    np.testing.assert_allclose(
        res.to_value(target_unit), ref.to_value(target_unit), rtol=1e-12, atol=1e-12
    )

    res_l = get_projected_inertia_tensor_luminosity_weighted(
        lum, pos, axis, R, reduced=reduced, max_iterations=max_iterations
    )
    assert res_l.dtype == np.float32
    assert res_l.shape == (27,)
    for b in range(9):
        ref_b = _reference_2d_inertia(
            lum[:, b], pos, axis, R, reduced=reduced, max_iterations=max_iterations
        )
        np.testing.assert_allclose(
            res_l.to_value(target_unit)[3 * b : 3 * (b + 1)],
            ref_b.to_value(target_unit),
            rtol=1e-6,
            atol=1e-6,
        )


def test_inertia_edge_cases():
    pos = unyt.unyt_array(np.ones((10, 3)), units="kpc")
    w = unyt.unyt_array(np.ones(10), units="Msun")
    R = unyt.unyt_quantity(50.0, units="kpc")
    assert get_weighted_inertia_tensor(w, pos, R, min_particles=20) is None
    assert get_weighted_projected_inertia_tensor(w, pos, 0, R, min_particles=20) is None

    pos_big = unyt.unyt_array(
        np.random.default_rng(0).normal(0, 10, (50, 3)), units="kpc"
    )
    w_big = unyt.unyt_array(np.ones(50), units="Msun")
    with pytest.raises(SearchRadiusTooSmallError):
        get_weighted_inertia_tensor(
            w_big, pos_big, R, search_radius=unyt.unyt_quantity(20.0, units="kpc")
        )
