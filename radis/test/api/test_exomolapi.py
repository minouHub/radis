import numpy as np
import pytest

from radis.api.exomolapi import _map_m0_parameter, check_code_level


@pytest.mark.fast
@pytest.mark.parametrize("bdat_list", [["a1"], ["a0", "a1"], ["a1", "a0"]])
def test_check_bdat_a1(bdat_list):
    bdat = {}
    bdat["code"] = bdat_list
    assert check_code_level(bdat) == "a1"


@pytest.mark.fast
@pytest.mark.parametrize("bdat_list", [["a0"]])
def test_check_bdat_a0(bdat_list):
    bdat = {}
    bdat["code"] = bdat_list
    assert check_code_level(bdat) == "a0"


@pytest.mark.fast
@pytest.mark.parametrize("bdat_list", [["a0", "a1", "a2"]])
def test_check_bdat_no_code_level(bdat_list):
    """a2 is not a valid code level"""
    bdat = {}
    bdat["code"] = bdat_list
    assert check_code_level(bdat) == None


@pytest.mark.fast
def test_map_m0_parameter_replaces_missing_values():
    import pandas as pd

    values = pd.Series([1, 2, 3])
    mapped, missing_count = _map_m0_parameter(values, {1: 0.1, 2: np.nan}, 0.07)

    assert missing_count == 2
    assert mapped.tolist() == [0.1, 0.07, 0.07]


@pytest.mark.fast
def test_make_j2b_beyond_table_uses_last_jlower():
    """J'' above the .broad table get the values of its largest J'' (as PyExoCross),
    J'' missing inside the table keep the defaults"""
    import pandas as pd

    from radis.api.exomolapi import make_j2b
    from radis.misc.warning import AccuracyWarning

    bdat = pd.DataFrame(
        {
            "code": ["a0", "a0", "a0"],
            "alpha_ref": [0.09, 0.08, 0.06],
            "n_Texp": [0.6, 0.55, 0.45],
            "jlower": [0, 1, 3],
        }
    )
    with pytest.warns(AccuracyWarning):
        j2alpha_ref, j2n_Texp = make_j2b(
            bdat, alpha_ref_default=0.07, n_Texp_default=0.5, jlower_max=6
        )
    assert j2alpha_ref.tolist() == [0.09, 0.08, 0.07, 0.06, 0.06, 0.06, 0.06]
    assert j2n_Texp.tolist() == [0.6, 0.55, 0.5, 0.45, 0.45, 0.45, 0.45]


@pytest.mark.fast
def test_broadening_from_recipes_layers_a0_m0():
    """Files mixing recipes (e.g. NH3: a0, m0, m1) use m0 where it has an entry
    (|m| = J'' for P and Q, J'' + 1 for R branch lines) and a0 elsewhere"""
    import pandas as pd

    from radis.api.exomolapi import broadening_from_recipes
    from radis.misc.warning import AccuracyWarning

    bdat = pd.DataFrame(
        {
            "code": ["a0", "a0", "a0", "m0", "m0", "m1"],
            "alpha_ref": [0.09, 0.08, 0.06, 0.11, 0.10, 0.5],
            "n_Texp": [0.6, 0.55, 0.45, 0.7, 0.65, 0.9],
            "jlower": [0, 1, 2, 1, 2, 1],
            "jupper": [np.nan] * 5 + [0],
        }
    )
    #               P(1)  Q(1)  R(1)  R(0)  P(2)  R(2)  Q(5)
    jlower = np.array([1, 1, 1, 0, 2, 2, 5])
    jupper = np.array([0, 1, 2, 1, 1, 3, 5])
    with pytest.warns(AccuracyWarning, match="m1"):
        alpha_ref, n_Texp = broadening_from_recipes(bdat, jlower, jupper)
    # |m|:            1     1     2     1     2     3(a0)  5 (a0, beyond: J''=2)
    assert alpha_ref.tolist() == [0.11, 0.11, 0.10, 0.11, 0.10, 0.06, 0.06]
    assert n_Texp.tolist() == [0.7, 0.7, 0.65, 0.7, 0.65, 0.45, 0.45]

    # m0 alone: |m| beyond the table carry its largest |m|
    m0 = bdat[bdat["code"] == "m0"]
    alpha_ref, _ = broadening_from_recipes(m0, jlower, jupper)
    assert alpha_ref.tolist() == [0.11, 0.11, 0.10, 0.11, 0.10, 0.10, 0.10]



@pytest.mark.fast
def test_broadening_from_recipes_signed_m0():
    """Older m0 tables (e.g. 27Al-1H__air.broad) use the signed m (-J'' for P,
    J'' for Q, J'' + 1 for R), with different P and R values, in any row order"""
    import pandas as pd

    from radis.api.exomolapi import broadening_from_recipes

    m0 = pd.DataFrame(
        {
            "code": ["m0"] * 7,
            "alpha_ref": [0.13, 0.21, 0.12, 0.22, 0.10, 0.11, 0.20],
            "n_Texp": [0.5] * 7,
            "jlower": [2, -2, 3, -3, 0, 1, -1],  # interleaved, as NH3 air
        }
    )
    #             P(1) Q(1) R(1) R(0) P(2) R(2) P(9) R(9) J''=1 -> 3
    jlower = np.array([1, 1, 1, 0, 2, 2, 9, 9, 1])
    jupper = np.array([0, 1, 2, 1, 1, 3, 8, 10, 3])
    alpha_ref, _ = broadening_from_recipes(m0, jlower, jupper)
    # m:             -1    1     2     1    -2     3    -3(min) 3(max)  none
    assert alpha_ref.tolist() == [0.20, 0.11, 0.13, 0.11, 0.21, 0.12, 0.22, 0.12, 0.07]


@pytest.mark.fast
def test_broadening_from_recipes_half_integer_signed_m0():
    """Half-integer J (e.g. 16O-1H__air.broad): m = -0.5 and +0.5 are distinct
    table entries, and the result does not depend on the table row order"""
    import pandas as pd

    from radis.api.exomolapi import broadening_from_recipes

    m0 = pd.DataFrame(
        {
            "code": ["m0"] * 6,
            "alpha_ref": [0.0790, 0.0785, 0.0780, 0.0775, 0.0770, 0.0765],
            "n_Texp": [0.70, 0.69, 0.68, 0.67, 0.66, 0.65],
            "jlower": [-1.5, -0.5, 0.5, 1.5, 2.5, -2.5],
        }
    )
    #               Q(0.5) R(0.5) P(1.5) Q(1.5) R(1.5) P(0.5)->m=-0.5
    jlower = np.array([0.5, 0.5, 1.5, 1.5, 1.5, 0.5])
    jupper = np.array([0.5, 1.5, 0.5, 1.5, 2.5, -0.5])
    # m:                0.5   1.5   -1.5   1.5   2.5   -0.5
    expected = [0.0780, 0.0775, 0.0790, 0.0775, 0.0770, 0.0785]
    for order in (m0, m0.iloc[::-1], m0.sample(frac=1, random_state=0)):
        alpha_ref, n_Texp = broadening_from_recipes(order, jlower, jupper)
        np.testing.assert_allclose(alpha_ref, expected)
        np.testing.assert_allclose(n_Texp, [0.68, 0.67, 0.70, 0.67, 0.66, 0.69])

    # |m| tables with half-integer m
    m0_abs = pd.DataFrame(
        {
            "code": ["m0"] * 3,
            "alpha_ref": [0.08, 0.07, 0.06],
            "n_Texp": [0.5] * 3,
            "jlower": [0.5, 1.5, 2.5],
        }
    )
    alpha_ref, _ = broadening_from_recipes(m0_abs, jlower, jupper)
    np.testing.assert_allclose(alpha_ref, [0.08, 0.07, 0.07, 0.07, 0.06, 0.08])


@pytest.mark.fast
def test_broadening_from_recipes_a5():
    """a5 (asymmetric tops): exact match on (J', Ka', Kc', J'', Ka'', Kc''),
    overriding the other recipes only on the lines it covers, no extrapolation.
    The a5 rows of the .broad file hold the six quantum numbers in the order
    J', Ka', Kc', J'', Ka'', Kc'', which read_broad places in the jlower,
    jupper, kalower, kclower, kaupper and kcupper columns"""
    import pandas as pd

    from radis.api.exomolapi import broadening_from_recipes

    bdat = pd.DataFrame(
        {
            "code": ["a0", "a0", "a0", "a5", "a5"],
            "alpha_ref": [0.05, 0.04, 0.03, 0.12, 0.24],
            "n_Texp": [0.50, 0.45, 0.40, 0.70, 0.60],
            "jlower": [0, 1, 2, 0, 1],          # a0: J''; a5: J'
            "jupper": [np.nan, np.nan, np.nan, 0, 1],   # a5: Ka'
            "kalower": [np.nan, np.nan, np.nan, 0, 1],  # a5: Kc'
            "kclower": [np.nan, np.nan, np.nan, 1, 2],  # a5: J''
            "kaupper": [np.nan, np.nan, np.nan, 1, 2],  # a5: Ka''
            "kcupper": [np.nan, np.nan, np.nan, 2, 0],  # a5: Kc''
        }
    )
    #          line 0  line 1  line 2  line 3
    # J''      1       1       2       0
    # J'       0       2       1       1
    # Ka''     1       2       2       0
    # Kc''     2       0       0       5
    # Ka'      0       0       1       1
    # Kc'      0       1       1       1
    jlower = np.array([1, 1, 2, 0])
    jupper = np.array([0, 2, 1, 1])
    alpha_ref, n_Texp = broadening_from_recipes(
        bdat,
        jlower,
        jupper,
        ka_lower=np.array([1, 2, 2, 0]),
        kc_lower=np.array([2, 0, 0, 5]),
        ka_upper=np.array([0, 0, 1, 1]),
        kc_upper=np.array([0, 1, 1, 1]),
    )
    # line 0: a5 (0, 0, 0, 1, 1, 2) -> 0.12/0.70
    # line 1: no a5 entry -> a0 J''=1 -> 0.04/0.45
    # line 2: a5 (1, 1, 1, 2, 2, 0) -> 0.24/0.60
    # line 3: no a5 entry -> a0 J''=0 -> 0.05/0.50
    assert alpha_ref.tolist() == [0.12, 0.04, 0.24, 0.05]
    assert n_Texp.tolist() == [0.70, 0.45, 0.60, 0.50]


@pytest.mark.fast
def test_broadening_from_recipes_a5_half_integer_j():
    """a5 with half-integer J (2J integer encoding on both sides)"""
    import pandas as pd

    from radis.api.exomolapi import broadening_from_recipes

    bdat = pd.DataFrame(
        {
            "code": ["a0", "a5"],
            "alpha_ref": [0.05, 0.20],
            "n_Texp": [0.50, 0.80],
            "jlower": [0, 1.5],            # a0: J''; a5: J'
            "jupper": [np.nan, 0],         # a5: Ka'
            "kalower": [np.nan, 1],        # a5: Kc'
            "kclower": [np.nan, 0.5],      # a5: J''
            "kaupper": [np.nan, 1],        # a5: Ka''
            "kcupper": [np.nan, 0],        # a5: Kc''
        }
    )
    #          line 0  line 1
    # J''      0.5     0.5
    # J'       1.5     1.5
    # Ka''     1       2  (line 1 misses the a5 entry)
    # Kc''     0       0
    # Ka'      0       0
    # Kc'      1       1
    jlower = np.array([0.5, 0.5])
    jupper = np.array([1.5, 1.5])
    alpha_ref, n_Texp = broadening_from_recipes(
        bdat,
        jlower,
        jupper,
        ka_lower=np.array([1, 2]),
        kc_lower=np.array([0, 0]),
        ka_upper=np.array([0, 0]),
        kc_upper=np.array([1, 1]),
    )
    assert alpha_ref.tolist() == [0.20, 0.05]
    assert n_Texp.tolist() == [0.80, 0.50]


@pytest.mark.fast
def test_broadening_from_recipes_a5_overrides_m0():
    """a5 has the highest priority: it overrides m0 on the lines it covers"""
    import pandas as pd

    from radis.api.exomolapi import broadening_from_recipes

    bdat = pd.DataFrame(
        {
            "code": ["a0", "a0", "m0", "a5"],
            "alpha_ref": [0.05, 0.04, 0.11, 0.12],
            "n_Texp": [0.50, 0.45, 0.70, 0.70],
            "jlower": [0, 1, 1, 0],        # a0: J''; m0: m; a5: J'
            "jupper": [np.nan, np.nan, np.nan, 0],   # a5: Ka'
            "kalower": [np.nan, np.nan, np.nan, 0],  # a5: Kc'
            "kclower": [np.nan, np.nan, np.nan, 1],  # a5: J''
            "kaupper": [np.nan, np.nan, np.nan, 1],  # a5: Ka''
            "kcupper": [np.nan, np.nan, np.nan, 2],  # a5: Kc''
        }
    )
    #          line 0 (Q(1): m=1)  line 1 (R(1): m=2)
    jlower = np.array([1, 1])
    jupper = np.array([0, 2])
    alpha_ref, n_Texp = broadening_from_recipes(
        bdat,
        jlower,
        jupper,
        ka_lower=np.array([1, 0]),
        kc_lower=np.array([2, 0]),
        ka_upper=np.array([0, 1]),
        kc_upper=np.array([0, 0]),
    )
    # line 0: m0 gives 0.11/0.70, a5 (0, 0, 0, 1, 1, 2) overrides -> 0.12/0.70
    # line 1: m=2 beyond the m0 table -> a0 J''=1 -> 0.04/0.45
    assert alpha_ref.tolist() == [0.12, 0.04]
    assert n_Texp.tolist() == [0.70, 0.45]


@pytest.mark.fast
def test_broadening_from_recipes_a5_duplicates_last_wins():
    """Repeated a5 6-tuples: the last table row wins (as in PyExoCross)"""
    import pandas as pd

    from radis.api.exomolapi import broadening_from_recipes

    bdat = pd.DataFrame(
        {
            "code": ["a5", "a5"],
            "alpha_ref": [0.10, 0.20],
            "n_Texp": [0.50, 0.90],
            "jlower": [0, 0],
            "jupper": [0, 0],
            "kalower": [0, 0],
            "kclower": [1, 1],
            "kaupper": [1, 1],
            "kcupper": [2, 2],
        }
    )
    jlower = np.array([1, 1])
    jupper = np.array([0, 2])
    alpha_ref, n_Texp = broadening_from_recipes(
        bdat,
        jlower,
        jupper,
        ka_lower=np.array([1, 0]),
        kc_lower=np.array([2, 2]),
        ka_upper=np.array([0, 0]),
        kc_upper=np.array([0, 0]),
    )
    assert alpha_ref.tolist() == [0.20, 0.07]
    assert n_Texp.tolist() == [0.90, 0.50]


@pytest.mark.fast
def test_broadening_from_recipes_a5_skipped_without_k_quantum_numbers():
    """a5 is skipped with a warning when the K quantum numbers are not
    available; the other recipes still apply"""
    import pandas as pd

    from radis.api.exomolapi import broadening_from_recipes
    from radis.misc.warning import AccuracyWarning

    bdat = pd.DataFrame(
        {
            "code": ["a0", "a5"],
            "alpha_ref": [0.05, 0.12],
            "n_Texp": [0.50, 0.70],
            "jlower": [0, 0],
            "jupper": [np.nan, 0],
            "kalower": [np.nan, 0],
            "kclower": [np.nan, 1],
            "kaupper": [np.nan, 1],
            "kcupper": [np.nan, 2],
        }
    )
    jlower = np.array([0])
    jupper = np.array([0])
    with pytest.warns(AccuracyWarning, match="a5"):
        alpha_ref, n_Texp = broadening_from_recipes(bdat, jlower, jupper)
    assert alpha_ref.tolist() == [0.05]
    assert n_Texp.tolist() == [0.50]


@pytest.mark.fast
def test_line_k_quantum_numbers(tmp_path):
    """a5 K quanta come from the line columns or from the cached states file,
    or are absent (None) for molecules without Ka/Kc quantum labels"""
    import pandas as pd

    from radis.api.exomolapi import MdbExomol
    from radis.api.hdf5 import DataFileManager

    (tmp_path / "FAKE.def").write_text(
        "EXOMOL.def # ID\n"
        " 17.0 # Isotopologue mass (Da) and (kg)\n"
        " 0 # Lifetime availability (1=yes, 0=no)\n"
        " 0 # Lande g-factor availability (1=yes, 0=no)\n"
        " 0.07 # Default value of Lorentzian half-width (in cm-1/bar)\n"
        " 1 # No. of quanta defined\n"
        "Ka # Quantum label 1\n"
        " 2 # No. of quanta defined\n"
        "Kc # Quantum label 2\n",
        encoding="utf-8",
    )

    mdb = MdbExomol.__new__(MdbExomol)  # skip __init__
    mdb.engine = "pytables"
    mdb.def_file = tmp_path / "FAKE.def"
    mdb.states_file = tmp_path / "FAKE.states.bz2"
    mgr = DataFileManager(engine="pytables")
    mdb.get_datafile_manager = lambda engine=None: mgr

    df = pd.DataFrame({"i_lower": [0, 1], "i_upper": [1, 2]})

    # No K quanta in the line dataframe nor in any cached states file
    assert mdb._line_k_quantum_numbers(df) == (None, None, None, None)

    # 1) columns of the line dataframe (skip_optional_data=False cache)
    df_ka = df.assign(Ka_l=[0, 1], Ka_u=[1, 2], Kc_l=[0, 0], Kc_u=[1, 3])
    ka_l, kc_l, ka_u, kc_u = mdb._line_k_quantum_numbers(df_ka)
    assert ka_l.tolist() == [0, 1]
    assert kc_l.tolist() == [0, 0]
    assert ka_u.tolist() == [1, 2]
    assert kc_u.tolist() == [1, 3]

    # 2) cached states file, indexed by i_lower / i_upper
    states = pd.DataFrame(
        {
            "i": [0, 1, 2],
            "E": [0.0, 1.0, 2.0],
            "g": [1, 1, 1],
            "J": [0, 1, 2],
            "Ka": [0, 1, 1],
            "Kc": [0, 2, 3],
        }
    )
    mgr.write(mgr.cache_file(mdb.states_file), states)
    ka_l, kc_l, ka_u, kc_u = mdb._line_k_quantum_numbers(df)
    assert ka_l.tolist() == [0, 1]
    assert kc_l.tolist() == [0, 2]
    assert ka_u.tolist() == [1, 1]
    assert kc_u.tolist() == [2, 3]

@pytest.mark.parametrize("engine", ["pytables", "vaex"])
@pytest.mark.parametrize("with_trans_wavenumber", [True, False])
def test_pickup_gE_line_positions_from_states(engine, with_trans_wavenumber):
    """nu_lines = E_upper - E_lower from the states file, even when the .trans
    wavenumber column disagrees (e.g. computed before MARVELisation)"""
    import warnings

    import pandas as pd

    from radis.api.exomolapi import pickup_gE

    states = pd.DataFrame(
        {
            "i": [1, 2, 3],
            "E": [0.0, 1431.977929, 2800.678343],
            "g": [4, 4, 4],
            "J": [0.5, 0.5, 0.5],
        }
    )
    trans = pd.DataFrame({"i_upper": [2, 3], "i_lower": [1, 2], "A": [1.0, 2.0]})
    if with_trans_wavenumber:
        trans["nu_lines"] = [1432.066979, 1368.738823]  # calculated energies
    if engine == "vaex":
        vaex = pytest.importorskip("vaex")
        states, trans = vaex.from_pandas(states), vaex.from_pandas(trans)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = pickup_gE(states, trans, {}, engine=engine)
    if engine == "vaex":
        out = out.to_pandas_df()
    out = out.sort_values("i_upper")

    np.testing.assert_allclose(out["nu_lines"], [1431.977929, 1368.700414])
    # E_upper is not kept (recoverable as nu_lines + elower)
    assert "eupper" not in out.columns
    np.testing.assert_allclose(
        out["nu_lines"] + out["elower"], [1431.977929, 2800.678343]
    )
    assert any("differ from the states-file" in str(x.message) for x in w) == (
        with_trans_wavenumber
    )


@pytest.mark.fast
@pytest.mark.parametrize("engine", ["pytables", "vaex"])
def test_cache_has_states_nu_lines(engine, tmp_path):
    """.trans caches are trusted only if flagged as written with line positions
    from the states file"""
    import pandas as pd

    from radis.api.exomolapi import NU_LINES_SOURCE_METADATA, cache_has_states_nu_lines
    from radis.api.hdf5 import DataFileManager

    if engine == "vaex":
        pytest.importorskip("vaex")
    mgr = DataFileManager(engine)
    df = pd.DataFrame({"nu_lines": [1.0, 2.0], "elower": [0.0, 1.0]})
    if engine == "vaex":
        import vaex

        df = vaex.from_pandas(df)
    cache_file = mgr.cache_file(tmp_path / "test.trans.bz2")
    mgr.write(cache_file, df)

    assert not cache_has_states_nu_lines(mgr, cache_file)  # old cache
    mgr.add_metadata(cache_file, NU_LINES_SOURCE_METADATA)
    assert cache_has_states_nu_lines(mgr, cache_file)
