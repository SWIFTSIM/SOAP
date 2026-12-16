import numpy as np
import pytest
import unyt

from SOAP.core.category_filter import CategoryFilter
from SOAP.core.result_set import ResultSet, concatenate
from SOAP.core.sleepy_recv import sleepy_recv
from SOAP.property_table import PropertyTable


def test_result_set_append_resize_trim_and_validation():
    rs = ResultSet(initial_size=2)
    u_mass = unyt.Unit("Msun")
    u_pos = unyt.Unit("Mpc")
    u_dimless = unyt.Unit("dimensionless")

    for i in range(10):
        # Mix same Unit object and newly constructed equivalent Unit object
        m_unit = u_mass if i % 2 == 0 else unyt.Unit("Msun")
        rs.append(
            {
                "Mass": (
                    unyt.unyt_array(np.float32(i + 1.5), units=m_unit),
                    "Total mass",
                    True,
                    0.0,
                ),
                "Pos": (
                    unyt.unyt_array(
                        np.array([i, i + 1, i + 2], dtype=np.float64), units=u_pos
                    ),
                    "Position",
                    False,
                    1.0,
                ),
                "Count": (
                    unyt.unyt_array(np.uint32(i), units=u_dimless),
                    "Particle count",
                    True,
                    None,
                ),
            }
        )

    assert len(rs) == 10
    rs.trim()
    assert rs.result_arrays["Mass"][0].shape == (10,)
    assert rs.result_arrays["Pos"][0].shape == (10, 3)
    assert rs.result_arrays["Count"][0].shape == (10,)
    np.testing.assert_allclose(
        rs.result_arrays["Mass"][0].value, np.arange(10, dtype=np.float32) + 1.5
    )
    np.testing.assert_array_equal(
        rs.result_arrays["Count"][0].value, np.arange(10, dtype=np.uint32)
    )
    assert rs.result_arrays["Mass"][0].units == u_mass
    assert rs.result_arrays["Pos"][0].units == u_pos

    # Unit mismatch raises
    with pytest.raises(Exception, match="units are inconsistent"):
        rs.append(
            {
                "Mass": (
                    unyt.unyt_array(np.float32(1.0), units=unyt.Unit("kg")),
                    "Total mass",
                    True,
                    0.0,
                ),
            }
        )

    # Dtype mismatch raises
    with pytest.raises(Exception, match="dtypes are inconsistent"):
        rs.append(
            {
                "Mass": (
                    unyt.unyt_array(np.float64(1.0), units=u_mass),
                    "Total mass",
                    True,
                    0.0,
                ),
            }
        )

    # Shape mismatch raises
    with pytest.raises(Exception, match="shapes are inconsistent"):
        rs.append(
            {
                "Pos": (
                    unyt.unyt_array(np.zeros(2, dtype=np.float64), units=u_pos),
                    "Position",
                    False,
                    1.0,
                ),
            }
        )


def test_result_set_concatenate():
    rs1 = ResultSet(initial_size=2)
    rs2 = ResultSet(initial_size=2)
    for i in range(3):
        rs1.append(
            {"Val": (unyt.unyt_array(np.float64(i), units="Msun"), "desc", True, 0.0)}
        )
    for i in range(3, 5):
        rs2.append(
            {"Val": (unyt.unyt_array(np.float64(i), units="Msun"), "desc", True, 0.0)}
        )

    out = concatenate([rs1, rs2])
    assert len(out) == 5
    np.testing.assert_array_equal(out.result_arrays["Val"][0].value, np.arange(5.0))


def test_category_filter_compression_metadata():
    cf = CategoryFilter(filters={})
    for prop in PropertyTable.full_property_list.values():
        full_name = f"SomeGroup/{prop.name}"
        meta = cf.get_compression_metadata(full_name)
        assert meta == {
            "Lossy compression filter": prop.lossy_compression_filter,
            "Is Compressed": False,
        }

    with pytest.raises(RuntimeError, match="Compression filter not found"):
        cf.get_compression_metadata("SomeGroup/NonExistentPropertyXYZ")


def test_sleepy_recv_backoff_capped(monkeypatch):
    delays = []

    class FakeRequest:
        def __init__(self):
            self.calls = 0

        def test(self, status=None):
            self.calls += 1
            if self.calls >= 20:
                return True, "payload"
            return False, None

    class FakeComm:
        def irecv(self, tag=None):
            return FakeRequest()

    monkeypatch.setattr("SOAP.core.sleepy_recv.time.sleep", delays.append)
    result = sleepy_recv(FakeComm(), tag=42)
    assert result == "payload"
    assert len(delays) == 19
    assert max(delays) <= 0.05
    assert delays[-1] == 0.05
