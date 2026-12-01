"""SHYFEM box-model output as fields on Ecospace patches, and capacity from them.

The files here are written by the tests; no SHYFEM output is used.
"""

import numpy as np
import pytest

from pypath.io.shyfem import read_box_series
from pypath.spatial import (
    EcospaceGrid,
    EcospaceParams,
    capacity_from_layers,
    create_linear_response,
    rsim_run_spatial,
    zone_series_layer,
)
from pypath.spatial.zone_fields import shyfem_box_layers

pytestmark = pytest.mark.filterwarnings(
    "ignore:Detritus fate of a detritus group to itself:UserWarning"
)


def _box_file(
    tmp_path,
    boxes=(1, 2, 3),
    hours=24 * 59,
    sections=True,
    name="b.txt",
    numbered=True,
):
    """An hourly boxes_2d.txt for January and February 2001.

    ``numbered=False`` writes the older section table, whose rows have no
    section number (``from to total positive negative``).

    temp = 10 x box in January and 20 x box in February; salt = box; volume
    = 1e6 x box. Records are stamped at the end of their hour, as SHYFEM's.
    """
    start = np.datetime64("2001-01-01T00:00:00")
    lines = ["#      idbox file_type     nvers", "#     473226         2         7"]
    for h in range(1, hours + 1):
        stamp = start + np.timedelta64(h, "h")
        month = (stamp - np.timedelta64(30, "m")).astype("datetime64[M]")
        factor = 10.0 if str(month) == "2001-01" else 20.0
        text = str(stamp).replace("T", "::")
        lines += [
            "# time record",
            f"   {252460800 + 3600 * h:.8f}      {text}",
            "#      boxes       nvars",
            f"          {len(boxes)}           3",
            "# box      temp      salt        volume",
        ]
        # boxes are written out of order on purpose
        for b in reversed(boxes):
            lines.append(f"   {b}  {factor * b:.5f}  {float(b):.5f}  {b * 1e6:.6E}")
        if sections:
            rows = [
                f"     {boxes[0]}    {boxes[1]}  0.500000E+02  0.700000E+02  0.200000E+02",
                f"    -1     {boxes[0]} -0.100000E+02  0.000000E+00  0.100000E+02",
            ]
            if numbered:
                header = (
                    "# section  from    to         total      positive      negative"
                )
                rows = [f"        {k}{row}" for k, row in enumerate(rows, start=1)]
            else:
                header = "# from    to         total      positive      negative"
            lines += ["#   sections", "          2", header, *rows]
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def _zone_grd(tmp_path, zone=None, nx=6, ny=2, size=1000.0):
    """nx x ny squares of two triangles; types 1, 2, 3 west to east by default."""
    zone = zone or (lambda ix, iy: 1 + ix // 2)
    lines, node = [], {}
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            node[(ix, iy)] = len(node) + 1
            lines.append(f"1 {node[(ix, iy)]} 0 {ix * size} {iy * size} 2.0")
    number = 0
    for iy in range(ny):
        for ix in range(nx):
            a, b = node[(ix, iy)], node[(ix + 1, iy)]
            c, d = node[(ix + 1, iy + 1)], node[(ix, iy + 1)]
            for tri in ((a, b, c), (a, c, d)):
                number += 1
                lines.append(f"2 {number} {zone(ix, iy)} 3 {tri[0]} {tri[1]} {tri[2]}")
    path = tmp_path / "zones.grd"
    path.write_text("\n".join(lines) + "\n")
    return path


# --- the reader -----------------------------------------------------------


def test_read_box_series_values_times_and_sections(tmp_path):
    series = read_box_series(_box_file(tmp_path, hours=48))
    assert series.boxes.tolist() == [1, 2, 3]  # sorted, whatever the file's order
    assert series.variables == ["temp", "salt", "volume"]
    assert series.values.shape == (48, 3, 3)
    assert series.times[0] == np.datetime64("2001-01-01T01:00:00")
    assert series.times[-1] == np.datetime64("2001-01-03T00:00:00")
    np.testing.assert_allclose(series.variable("temp")[0], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(series.variable("volume")[5], [1e6, 2e6, 3e6])
    assert series.section_from.tolist() == [1, -1]
    assert series.section_to.tolist() == [2, 1]
    assert series.section_flow.shape == (48, 2, 3)
    np.testing.assert_allclose(series.section_flow[0, 0], [50.0, 70.0, 20.0])
    with pytest.raises(KeyError, match="oxygen"):
        series.variable("oxygen")


def test_the_older_section_table_without_section_numbers_is_read(tmp_path):
    older = read_box_series(_box_file(tmp_path, hours=48, numbered=False))
    newer = read_box_series(_box_file(tmp_path, hours=48, name="n.txt"))
    assert older.section_from.tolist() == [1, -1]
    assert older.section_to.tolist() == [2, 1]
    np.testing.assert_array_equal(older.section_flow, newer.section_flow)
    np.testing.assert_array_equal(older.values, newer.values)


def _older_box_file(tmp_path, hours=48, drop_obc_at=None, name="old.txt"):
    """The older boxes_2d.txt layout (e.g. 2009-2015 runs): "# new time
    record", a box header with the count only, sections without numbers and
    the open boundaries in an "OBC" table, its first row a "0 0" placeholder.
    ``drop_obc_at`` leaves that hour's OBC table out."""
    start = np.datetime64("2001-01-01T00:00:00")
    lines = []
    for h in range(1, hours + 1):
        stamp = start + np.timedelta64(h, "h")
        lines += [
            "# new time record",
            f"   {252460800 + 3600 * h:.6f}      {str(stamp).replace('T', '::')}",
            "#      boxes",
            "          2",
            "# box      temp      salt",
            f"    1   {1.0 + h:.5f}   0.50000",
            f"    2   {2.0 + h:.5f}   5.00000",
            "#   sections",
            "          1",
            "# from    to         total      positive      negative",
            "     1     2  0.850746E+02  0.928363E+02  0.776167E+01",
        ]
        if h != drop_obc_at:
            lines += [
                "#        OBC",
                "           2",
                "# from    to         total      positive      negative",
                "     0     0  0.000000E+00  0.000000E+00  0.000000E+00",
                "    -2     2  0.395225E+03  0.395225E+03  0.000000E+00",
            ]
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_whole_older_layout_is_read(tmp_path):
    series = read_box_series(_older_box_file(tmp_path))
    assert series.boxes.tolist() == [1, 2]
    assert series.variables == ["temp", "salt"]
    assert series.values.shape == (48, 2, 2)
    np.testing.assert_allclose(series.variable("temp")[0], [2.0, 3.0])
    # the OBC row is kept as a section from a negative box; "0 0" is dropped
    assert series.section_from.tolist() == [1, -2]
    assert series.section_to.tolist() == [2, 2]
    np.testing.assert_allclose(series.section_flow[0, 0], [85.0746, 92.8363, 7.76167])
    np.testing.assert_allclose(series.section_flow[0, 1], [395.225, 395.225, 0.0])


def test_an_older_record_without_its_obc_table_is_refused(tmp_path):
    with pytest.raises(ValueError, match="OBC table"):
        read_box_series(_older_box_file(tmp_path, drop_obc_at=10))


def test_an_indented_section_header_still_finds_the_numbered_columns(tmp_path):
    path = _box_file(tmp_path, hours=4)
    text = path.read_text().replace("# section  from", "   # section  from")
    path.write_text(text)
    series = read_box_series(path)
    assert series.section_from.tolist() == [1, -1]
    np.testing.assert_allclose(series.section_flow[0, 0], [50.0, 70.0, 20.0])


@pytest.mark.parametrize("cut", ["count", "rows"])
def test_an_older_file_cut_inside_its_last_obc_table_keeps_the_rest(tmp_path, cut):
    path = _older_box_file(tmp_path, hours=5)
    lines = path.read_text().splitlines()
    last_obc = max(i for i, line in enumerate(lines) if line.strip() == "#        OBC")
    # end after the OBC count line, or after the first of its two rows
    end = last_obc + (2 if cut == "count" else 4)
    path.write_text("\n".join(lines[:end]) + "\n")
    series = read_box_series(path)
    assert len(series.times) == 4
    assert series.section_from.tolist() == [1, -2]
    assert series.section_flow.shape == (4, 2, 3)


def test_obc_ends_of_a_discarded_last_record_are_not_kept(tmp_path):
    # one complete record, then a last record that has sections and an OBC
    # table but no box table: it is left out, and so are its boundaries
    path = _older_box_file(tmp_path, hours=1)
    path.write_text(
        path.read_text()
        + "\n".join(
            [
                "# new time record",
                "   252468000.000000      2001-01-01::02:00:00",
                "#   sections",
                "          1",
                "# from    to         total      positive      negative",
                "     1     2  0.100000E+01  0.100000E+01  0.000000E+00",
                "#        OBC",
                "           1",
                "# from    to         total      positive      negative",
                "    -7     1  0.100000E+01  0.100000E+01  0.000000E+00",
            ]
        )
        + "\n"
    )
    series = read_box_series(path)
    assert len(series.times) == 1
    assert series.section_from.tolist() == [1, -2]
    assert series.section_flow.shape == (1, 2, 3)


def test_an_older_file_round_trips_through_the_monthly_box_file(tmp_path):
    from pypath.io.shyfem import _read_box_netcdf, write_box_netcdf

    monthly = read_box_series(_older_box_file(tmp_path, hours=24 * 40), monthly=True)
    back = _read_box_netcdf(write_box_netcdf(monthly, tmp_path / "m.nc"))
    assert back.section_from.tolist() == [1, -2]
    np.testing.assert_allclose(back.values, monthly.values, rtol=1e-6)
    np.testing.assert_allclose(back.section_flow, monthly.section_flow, rtol=1e-6)


def test_read_box_series_without_sections_and_with_a_record_limit(tmp_path):
    series = read_box_series(
        _box_file(tmp_path, hours=30, sections=False), max_records=10
    )
    assert series.values.shape == (10, 3, 3)
    assert series.section_flow.shape == (10, 0, 3)


def test_read_box_series_refuses_absurd_counts_and_empty_files(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text(
        "# time record\n 1.0 2001-01-01::01:00:00\n# boxes nvars\n 90000000 3\n"
    )
    with pytest.raises(ValueError, match="90000000 boxes"):
        read_box_series(path)
    path.write_text("# nothing here\n")
    with pytest.raises(ValueError, match="no time record"):
        read_box_series(path)


def test_read_box_series_refuses_a_record_whose_boxes_change(tmp_path):
    text = _box_file(tmp_path, hours=2, sections=False).read_text().splitlines()
    text[-1] = text[-1].replace("   1 ", "   7 ", 1)
    path = tmp_path / "changed.txt"
    path.write_text("\n".join(text) + "\n")
    with pytest.raises(ValueError, match="boxes differ"):
        read_box_series(path)


# --- series onto patches --------------------------------------------------


def test_monthly_means_by_zone_id_not_by_position(tmp_path):
    series = read_box_series(_box_file(tmp_path))
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    layer = zone_series_layer(
        series.times,
        series.variable("temp"),
        series.boxes,
        grid,
        name="temp",
        units="celsius",
    )
    assert layer.values.shape == (2, 3)
    np.testing.assert_allclose(layer.values[0], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(layer.values[1], [20.0, 40.0, 60.0])
    np.testing.assert_allclose(layer.times, [0.0, 1 / 12])
    # held for the month: month k covers k/12 up to (k+1)/12
    january, february = [10, 20, 30], [20, 40, 60]
    np.testing.assert_allclose(layer.get_value_at_time(0.0), january)
    np.testing.assert_allclose(layer.get_value_at_time(0.999 / 12), january)
    np.testing.assert_allclose(layer.get_value_at_time(1 / 12), february)  # exact
    np.testing.assert_allclose(layer.get_value_at_time(1.99 / 12), february)
    # outside the series: the first mean before it, the last after it
    np.testing.assert_allclose(layer.get_value_at_time(-0.5), january)
    np.testing.assert_allclose(layer.get_value_at_time(7.0), february)

    # the series in another zone order gives the same layer
    order = np.array([2, 0, 1])
    shuffled = zone_series_layer(
        series.times,
        series.variable("temp")[:, order],
        series.boxes[order],
        grid,
        name="temp",
        units="celsius",
    )
    np.testing.assert_allclose(shuffled.values, layer.values)


def test_a_start_date_moves_the_time_axis_and_months_before_it_are_dropped(tmp_path):
    series = read_box_series(_box_file(tmp_path))
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    kwargs = dict(name="temp", units="celsius")
    early = zone_series_layer(
        series.times, series.variable("temp"), series.boxes, grid,
        start="2000-07-01", **kwargs,
    )  # fmt: skip
    np.testing.assert_allclose(early.times, [6 / 12, 7 / 12])
    late = zone_series_layer(
        series.times, series.variable("temp"), series.boxes, grid,
        start="2001-02-01", **kwargs,
    )  # fmt: skip
    np.testing.assert_allclose(late.times, [0.0])
    np.testing.assert_allclose(late.values[0], [20.0, 40.0, 60.0])
    with pytest.raises(ValueError, match="no data on or after"):
        zone_series_layer(
            series.times, series.variable("temp"), series.boxes, grid,
            start="2005-01-01", **kwargs,
        )  # fmt: skip


def test_elements_take_the_value_of_their_box(tmp_path):
    series = read_box_series(_box_file(tmp_path))
    grd = _zone_grd(tmp_path)
    elements = EcospaceGrid.from_shyfem_grd(grd, patches="element")
    assert (
        elements.cell_metadata["type"].tolist()
        == [1] * 4 + [2] * 4 + [3] * 4 + [1] * 4 + [2] * 4 + [3] * 4
    )
    layers = shyfem_box_layers(series, elements, variables=["salt"])
    salt = layers.get_layer_at_time("salt", 0.0)
    np.testing.assert_allclose(salt, elements.cell_metadata["type"].to_numpy())


def test_a_patch_whose_zone_is_not_in_the_series_is_named(tmp_path):
    series = read_box_series(_box_file(tmp_path, boxes=(1, 2)))
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    with pytest.raises(ValueError, match=r"zones? 3"):
        shyfem_box_layers(series, grid)


def test_shyfem_box_layers_names_units_and_skips_volume_by_default(tmp_path):
    series = read_box_series(_box_file(tmp_path))
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    drivers = shyfem_box_layers(series, grid)
    assert sorted(drivers.layer_names) == ["salt", "temp", "volume"]
    assert drivers.layers["temp"].units == "celsius"
    assert drivers.layers["salt"].units == "psu"
    assert drivers.n_patches == 3


# --- capacity from layers -------------------------------------------------


def _drivers(tmp_path, grid):
    return shyfem_box_layers(read_box_series(_box_file(tmp_path)), grid)


def test_capacity_is_one_for_groups_without_a_response(tmp_path):
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    capacity = capacity_from_layers(_drivers(tmp_path, grid), {}, n_groups=5)
    assert capacity.shape == (5, 3)
    assert np.all(capacity == 1.0)


def test_capacity_is_the_time_mean_of_the_response_by_group_name(tmp_path):
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    drivers = _drivers(tmp_path, grid)
    # fresh-water group: suitable at salt 1, unsuitable from salt 3
    fresh = create_linear_response(1.0, 3.0, increasing=False)
    warm = create_linear_response(0.0, 60.0)  # rises with temperature
    names = ["Phyto", "Zoo", "Fish", "Det", "Fleet"]
    capacity = capacity_from_layers(
        drivers,
        {"Fish": {"salt": fresh}, 1: {"temp": warm, "salt": fresh}},
        group_names=names,
    )
    np.testing.assert_allclose(capacity[2], [1.0, 0.5, 0.0])
    # Zoo: mean over January and February of temp response x salt response
    january = np.array([10, 20, 30]) / 60.0
    february = np.array([20, 40, 60]) / 60.0
    np.testing.assert_allclose(
        capacity[1], 0.5 * (january + february) * [1.0, 0.5, 0.0]
    )
    assert np.all(capacity[[0, 3, 4]] == 1.0)
    at_january = capacity_from_layers(
        drivers, {"Zoo": {"temp": warm}}, group_names=names, when=0.0
    )
    np.testing.assert_allclose(at_january[1], january)
    with pytest.raises(KeyError, match="Cod"):
        capacity_from_layers(drivers, {"Cod": {"salt": fresh}}, group_names=names)
    with pytest.raises(KeyError, match="oxygen"):
        capacity_from_layers(drivers, {"Fish": {"oxygen": fresh}}, group_names=names)


def test_boxes_and_their_elements_run_alike_without_movement(
    tmp_path, spatial_scenario
):
    """A box field broadcast to elements: the element run, summed to boxes, is the box run."""
    scenario, _ = spatial_scenario
    grd = _zone_grd(
        tmp_path, zone=lambda ix, iy: 1 if ix == 0 else (2 if ix < 3 else 3)
    )
    series = read_box_series(_box_file(tmp_path))
    n_rows = scenario.params.NUM_GROUPS + 1
    fresh = create_linear_response(0.0, 6.0, increasing=False)

    def run(patches):
        grid = EcospaceGrid.from_shyfem_grd(grd, patches=patches)
        capacity = capacity_from_layers(
            shyfem_box_layers(series, grid), {2: {"salt": fresh}}, n_groups=n_rows
        )
        ecospace = EcospaceParams(
            grid=grid,
            habitat_preference=np.ones((n_rows, grid.n_patches)),
            habitat_capacity=capacity,
            dispersal_rate=np.zeros(n_rows),
            advection_enabled=np.zeros(n_rows, dtype=bool),
            gravity_strength=np.zeros(n_rows),
        )
        out = rsim_run_spatial(scenario, ecospace=ecospace, years=range(1, 3))
        return grid, out.out_Biomass_spatial

    boxes, by_box = run("type")
    assert boxes.patch_areas.tolist() == pytest.approx([2.0, 4.0, 6.0])  # unequal
    elements, by_element = run("element")
    box_of = np.searchsorted(boxes.patch_ids, elements.cell_metadata["type"])
    summed = np.zeros_like(by_box)
    for patch in range(elements.n_patches):
        summed[:, :, box_of[patch]] += by_element[:, :, patch]
    np.testing.assert_allclose(summed, by_box, rtol=1e-9, atol=1e-12)
    assert not np.allclose(by_box[-1, 3, 0] / 2.0, by_box[-1, 3, 2] / 6.0)  # it varies


def test_every_month_boundary_of_a_run_reads_its_own_month():
    """A run's clock is month / 12: that is the first instant of the month."""
    from pypath.spatial import EnvironmentalLayer

    layer = EnvironmentalLayer(
        name="x",
        units="",
        values=np.arange(240.0).reshape(240, 1),
        times=np.arange(240) / 12.0,
        hold=True,
    )
    for month in range(240):
        assert layer.get_value_at_time(month / 12)[0] == month
        assert layer.get_value_at_time(month * (1 / 12))[0] == month


def test_a_patch_of_mixed_types_takes_its_commonest_type(tmp_path):
    grd = _zone_grd(tmp_path)  # 24 triangles: types 1, 2, 3 west to east, twice
    # caller zones: A = the first ten triangles (types 1 x4, 2 x4, 3 x2)
    zones = np.array([5] * 10 + [9] * 14)
    grid = EcospaceGrid.from_shyfem_grd(grd, patches=zones)
    assert grid.patch_ids.tolist() == [5, 9]
    assert grid.cell_metadata["type"].tolist()[1] == 3  # 2 + 4 of type 3 in zone 9
    assert grid.cell_metadata["type"].tolist()[0] in (1, 2)  # a tie of four each
    by_type = EcospaceGrid.from_shyfem_grd(grd, patches="type")
    assert by_type.cell_metadata["type"].tolist() == [1, 2, 3]


def test_monthly_means_made_while_reading_give_the_same_layers(tmp_path):
    path = _box_file(tmp_path)
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    full = read_box_series(path)
    monthly = read_box_series(path, monthly=True)
    assert monthly.monthly and not full.monthly
    assert monthly.times.tolist() == [
        np.datetime64("2001-01-01T00:00:00").item(),
        np.datetime64("2001-02-01T00:00:00").item(),
    ]
    assert monthly.values.shape == (2, 3, 3)
    assert monthly.section_flow.shape == (2, 2, 3)
    np.testing.assert_allclose(monthly.section_flow[1, 0], [50.0, 70.0, 20.0])
    a, b = shyfem_box_layers(full, grid), shyfem_box_layers(monthly, grid)
    for name in ("temp", "salt", "volume"):
        np.testing.assert_allclose(b.layers[name].values, a.layers[name].values)
        np.testing.assert_allclose(b.layers[name].times, a.layers[name].times)


def _records(tmp_path, hours):
    """The lines of a box file, split into its records."""
    lines = _box_file(tmp_path, hours=hours).read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line == "# time record"]
    return lines[: starts[0]], [
        lines[a:b] for a, b in zip(starts, starts[1:] + [len(lines)])
    ]


def test_a_record_without_its_box_table_is_refused_not_shifted(tmp_path):
    """Record 2 without a table must not give record 3's values its time."""
    head, records = _records(tmp_path, hours=3)
    records[1] = records[1][:2]  # the time stamp only
    path = tmp_path / "gap.txt"
    path.write_text("\n".join(head + sum(records, [])) + "\n")
    with pytest.raises(ValueError, match="2001-01-01T02:00:00 has no box table"):
        read_box_series(path)


def test_a_record_without_its_section_table_is_refused(tmp_path):
    head, records = _records(tmp_path, hours=3)
    cut = records[1].index("#   sections")
    records[1] = records[1][:cut]
    path = tmp_path / "gap.txt"
    path.write_text("\n".join(head + sum(records, [])) + "\n")
    with pytest.raises(ValueError, match="has no section table"):
        read_box_series(path)


@pytest.mark.parametrize("monthly", [False, True])
def test_a_last_record_cut_short_is_left_out_of_values_and_flows(tmp_path, monthly):
    """January complete, then one February record whose sections are missing."""
    head, records = _records(tmp_path, hours=24 * 31 + 1)
    cut = records[-1].index("#   sections")
    records[-1] = records[-1][:cut]
    path = tmp_path / "short.txt"
    path.write_text("\n".join(head + sum(records, [])) + "\n")
    series = read_box_series(path, monthly=monthly)
    expected = 1 if monthly else 24 * 31
    assert len(series.times) == expected
    assert series.values.shape[0] == series.section_flow.shape[0] == expected
    np.testing.assert_allclose(series.variable("temp")[-1], [10.0, 20.0, 30.0])


def test_both_ways_of_making_monthly_means_put_a_record_in_the_same_month(tmp_path):
    """Stamps ten minutes past the hour: 00:10 on 1 February is February's."""
    lines = _box_file(tmp_path, hours=24 * 40).read_text().replace(":00:00", ":10:00")
    path = tmp_path / "offset.txt"
    path.write_text(lines)
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    full, monthly = read_box_series(path), read_box_series(path, monthly=True)
    a, b = shyfem_box_layers(full, grid), shyfem_box_layers(monthly, grid)
    np.testing.assert_allclose(b.layers["temp"].values, a.layers["temp"].values)
    np.testing.assert_allclose(b.layers["temp"].times, a.layers["temp"].times)


def test_one_record_ending_at_midnight_on_the_first_belongs_to_the_month_before(
    tmp_path,
):
    grid = EcospaceGrid.from_shyfem_grd(_zone_grd(tmp_path), patches="type")
    stamp = np.array(["2001-02-01T00:00:00"], dtype="datetime64[s]")
    values = np.array([[1.0, 2.0, 3.0]])
    kwargs = dict(name="x", start="2001-01-01")
    ended = zone_series_layer(stamp, values, [1, 2, 3], grid, **kwargs)
    np.testing.assert_allclose(ended.times, [0.0])  # January
    stamped = zone_series_layer(
        stamp, values, [1, 2, 3], grid, stamped_at_end=False, **kwargs
    )
    np.testing.assert_allclose(stamped.times, [1 / 12])  # February
