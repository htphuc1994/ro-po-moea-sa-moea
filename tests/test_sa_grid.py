"""The grid figure of the SA-versus-base contrasts: what it counts and that it is drawn."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analysis  # noqa: E402


def contrast(diff, lo, hi, p_holm=0.9):
    return {"diff": diff, "lo": lo, "hi": hi, "p_holm": p_holm}


def summary():
    """One instance. SA is better on terminal cash for every base, with an interval that excludes zero
    for NSGA-II only; SA is worse on HV, significantly so for SPEA2; SA has the larger (worse) SP; the
    MOEA/D coverage pair is stored in the other order and favours SA once flipped."""
    pairs = {key: {} for key in ("cash", "hv", "sp", "cs")}
    for b in analysis.BASES:
        a = f"{b}+sa"
        pairs["cash"][f"{a}|{b}"] = contrast(5.0, 1.0, 9.0) if b == "nsga2" else contrast(5.0, -2.0, 12.0)
        pairs["hv"][f"{a}|{b}"] = contrast(-0.03, -0.05, -0.01, 0.01) if b == "spea2" else contrast(-0.01, -0.04, 0.02)
        pairs["sp"][f"{a}|{b}"] = contrast(0.002, -0.001, 0.005)
        if b == "moead":
            pairs["cs"][f"{b}|{a}"] = contrast(-0.2, -0.5, 0.1)      # base minus SA: SA better
        else:
            pairs["cs"][f"{a}|{b}"] = contrast(-0.1, -0.4, 0.2)
    return {"vn30_2023": {"contrasts": pairs}, "milp": [{"not": "an instance"}]}


def test_cells_follow_signs_intervals_and_holm():
    cells = {(c["key"], c["base"]): c for c in analysis.sa_grid(summary())}
    assert len(cells) == 16
    assert all(cells[("cash", b)]["better"] for b in analysis.BASES)
    assert [b for b in analysis.BASES if cells[("cash", b)]["excl"]] == ["nsga2"]
    assert not any(cells[("sp", b)]["better"] for b in analysis.BASES)       # lower SP is better
    flipped = cells[("cs", "moead")]
    assert flipped["better"] and flipped["diff"] == 0.2 and not flipped["excl"]
    assert [k for k, c in cells.items() if c["sig"]] == [("hv", "spea2")]


def test_figure_is_written_and_reports_its_counts(tmp_path):
    path = tmp_path / "fig_sa_grid.pdf"
    counts = analysis.sa_grid_figure(summary(), str(path))
    assert path.stat().st_size > 0
    assert counts["cells"] == 16
    assert counts["better"] == {"cash": 4, "hv": 0, "sp": 0, "cs": 1}
    assert counts["excl"] == {"cash": 1, "hv": 1, "sp": 0, "cs": 0}
    assert [s[:3] for s in counts["sig"]] == [("vn30_2023", "hv", "spea2")]
