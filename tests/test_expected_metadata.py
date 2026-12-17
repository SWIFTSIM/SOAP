"""
Check that the metadata used to write a catalogue with no halos is the same
as the metadata of a catalogue with halos, so that empty catalogues have the
same structure as other catalogues.

The metadata for computed halos comes from ResultSet.get_metadata(). With no
halos it comes from HaloProperty.expected_metadata() (tested here) and
halo_tasks.input_halo_metadata() instead.
"""

import unyt
from mpi4py import MPI

from SOAP.core.parameter_file import ParameterFile
from SOAP.core.result_set import ResultSet

from dummy_halo_generator import DummyHaloGenerator
from test_expected_dataset_names import ALIASES, _build_calculators


def _metadata_from_results(halo_results):
    """
    Return the metadata ResultSet.get_metadata() gives for the list of
    halo_result dicts.
    """
    results = ResultSet(initial_size=1)
    for halo_result in halo_results:
        results.append(halo_result)
    return results.get_metadata(MPI.COMM_SELF)


def _setup():
    dummy_halos = DummyHaloGenerator(8161)
    parameters = ParameterFile(parameter_dictionary={"aliases": ALIASES})
    dummy_halos.get_cell_grid().snapshot_datasets.setup_aliases(
        parameters.get_aliases()
    )
    for halo_type in (
        "ApertureProperties",
        "SOProperties",
        "ProjectedApertureProperties",
        "SubhaloProperties",
    ):
        parameters.get_halo_type_variations(halo_type)
    return dummy_halos, parameters


def _check_expected_metadata(record_timings):
    dummy_halos, parameters = _setup()
    calculators = _build_calculators(dummy_halos, parameters)
    for calc in calculators.values():
        calc.record_timings = record_timings

    halo_results = {group_name: [] for group_name in calculators}
    for i in range(3):
        input_halo, data, _, _, _, particle_numbers = dummy_halos.get_random_halo(
            [10, 100, 1000, 10000]
        )
        halo_result_template = dummy_halos.get_halo_result_template(particle_numbers)

        for group_name, calc in calculators.items():
            input_data = {}
            for ptype in calc.particle_properties:
                if ptype in data:
                    input_data[ptype] = {
                        dset: data[ptype][dset]
                        for dset in calc.particle_properties[ptype]
                        if dset in data[ptype]
                    }
            # As in test_expected_dataset_names_matches_calculate
            if group_name == "BoundSubhalo":
                halo_result = {}
                search_radius = 0.0 * unyt.kpc
            else:
                halo_result = dict(halo_result_template)
                search_radius = 10000.0 * unyt.kpc
            before = set(halo_result)

            calc.calculate(input_halo, search_radius, input_data, halo_result)

            halo_results[group_name].append(
                {
                    name: value
                    for name, value in halo_result.items()
                    if (name == group_name or name.startswith(f"{group_name}/"))
                    and name not in before
                }
            )

    for group_name, calc in calculators.items():
        computed = _metadata_from_results(halo_results[group_name])
        expected = calc.expected_metadata()
        assert [m[0] for m in computed] == [m[0] for m in expected], group_name
        for computed_md, expected_md in zip(computed, expected):
            assert computed_md == expected_md, (
                f"{group_name}: metadata differs\n"
                f"  computed: {computed_md}\n  expected: {expected_md}"
            )


def test_expected_metadata_matches_calculate():
    """
    HaloProperty.expected_metadata() should give exactly the metadata of the
    datasets calculate() writes.
    """
    _check_expected_metadata(record_timings=False)


def test_expected_metadata_matches_calculate_with_timings():
    """
    As above, with the timing datasets written when recording property timings.
    """
    _check_expected_metadata(record_timings=True)


if __name__ == "__main__":
    test_expected_metadata_matches_calculate()
    test_expected_metadata_matches_calculate_with_timings()
    print("Tests passed.")
