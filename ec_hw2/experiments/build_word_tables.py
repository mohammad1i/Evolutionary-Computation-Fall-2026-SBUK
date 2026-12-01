from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path


def _fmt(val: str | float, is_int_like: bool = False) -> str:
    x = float(val)
    if math.isnan(x):
        return "—"
    if is_int_like:
        return f"{x:.2f}"
    if x == 0.0:
        return "0"
    if 1e-2 <= abs(x) < 1e3:
        return f"{x:.3f}"
    return f"{x:.2e}"


def _read_csv(path: Path) -> list[dict[str, str]] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _render_table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = "".join(f"<td>{html.escape(cell)}</td>" for cell in row)
        trs.append(f"<tr>{tds}</tr>")
    return (
        f"<h2>{html.escape(title)}</h2>\n"
        f"<table>\n<thead><tr>{ths}</tr></thead>\n"
        f"<tbody>\n" + "\n".join(trs) + "\n</tbody>\n</table>\n"
    )


def _pending_block(title: str, missing_file: Path) -> str:
    return (
        f"<h2>{html.escape(title)}</h2>\n"
        f"<p class='pending'>[Pending data: run pipeline to generate "
        f"<code>{html.escape(missing_file.name)}</code>]</p>\n"
    )


def build_word_tables(results_dir: Path, out_html: Path) -> Path:
    tbl_in = results_dir / "tables"
    out_html.parent.mkdir(parents=True, exist_ok=True)
    sections: list[str] = []

    # 1. Part A Summary
    p = tbl_in / "part_a_summary.csv"
    rows = _read_csv(p)
    if rows is None:
        sections.append(_pending_block("Table 1 — Part A: Final Error Summary (30 runs)", p))
    else:
        body = [
            [
                r["problem"].title(),
                r["dim"],
                r["selector"],
                _fmt(r["best"]),
                _fmt(r["median"]),
                _fmt(r["iqr"]),
                f"{_fmt(r['mean'])} ± {_fmt(r['std'])}",
                _fmt(r["worst"]),
                f"{100.0 * float(r['success_rate']):.1f}%",
                f"{r['stop_gen']}/{r['stop_eval']}",
            ]
            for r in rows
        ]
        sections.append(
            _render_table(
                "Table 1 — Part A: Final Error Summary (30 runs, seeds 0–29)",
                ["Problem", "n", "Sel.", "Best", "Median", "IQR", "Mean ± Std", "Worst", "Success (<1e-4)", "Stop (G/E)"],
                body,
            )
        )

    # 2. Part A Wilcoxon-Holm
    p = tbl_in / "part_a_wilcoxon.csv"
    rows = _read_csv(p)
    if rows is None:
        sections.append(_pending_block("Table 2 — Part A: Wilcoxon Rank-Sum (Holm-Corrected)", p))
    else:
        body = [
            [
                r["label"],
                _fmt(r["median_a"]),
                _fmt(r["median_b"]),
                _fmt(r["p_raw"]),
                _fmt(r["p_holm"]),
                "Yes" if r["significant"] == "True" else "No",
            ]
            for r in rows
        ]
        sections.append(
            _render_table(
                "Table 2 — Part A: Wilcoxon Rank-Sum Test (RWS vs. SUS, Holm α=0.05)",
                ["Configuration", "Median RWS", "Median SUS", "p_raw", "p_Holm", "Significant"],
                body,
            )
        )

    # 3. Part B Summary
    p = tbl_in / "part_b_summary.csv"
    rows = _read_csv(p)
    if rows is None:
        sections.append(_pending_block("Table 3 — Part B: N-Queens Summary (30 runs)", p))
    else:
        body = []
        for r in rows:
            solved = int(r["n_solved"])
            g_str = f"{float(r['gens_median_solved']):.1f} ({float(r['gens_iqr_solved']):.1f})" if solved else "—"
            e_str = f"{float(r['evals_median_solved']):.0f} ({float(r['evals_iqr_solved']):.0f})" if solved else "—"
            body.append(
                [
                    r["N"],
                    r["crossover"],
                    r["selector"],
                    f"{solved}/{r['n_runs']} ({100.0 * float(r['success_rate']):.0f}%)",
                    g_str,
                    e_str,
                    f"{float(r['attacks_median']):.1f} ({float(r['attacks_iqr']):.1f})",
                    f"{float(r['attacks_mean']):.2f} ± {float(r['attacks_std']):.2f}",
                    f"{float(r['hamming_div_mean']):.3f} ± {float(r['hamming_div_std']):.3f}",
                ]
            )
        sections.append(
            _render_table(
                "Table 3 — Part B: N-Queens Results (30 runs, modulo-N repair)",
                ["N", "Crossover", "Sel.", "Success", "Gens Med (IQR)", "Evals Med (IQR)", "Attacks Med (IQR)", "Attacks Mean ± Std", "Mean Hamming Div"],
                body,
            )
        )

    # 4. Part C5 Verification
    p = tbl_in / "part_c_c5.csv"
    rows = _read_csv(p)
    if rows is None:
        sections.append(_pending_block("Table 4 — Part C5: Empirical Selection Verification (10^5 trials)", p))
    else:
        body = [
            [
                r["i"],
                f"{float(r['p_i']):.5f}",
                f"{float(r['M_p_i']):.2f}",
                f"{float(r['rws_mean']):.5f}",
                f"{float(r['sus_mean']):.5f}",
                f"{float(r['theo_rws_var']):.5f}",
                f"{float(r['rws_var']):.5f}",
                f"{float(r['theo_sus_var']):.5f}",
                f"{float(r['sus_var']):.5f}",
                f"[{r['sus_min']}, {r['sus_max']}]",
            ]
            for r in rows
        ]
        sections.append(
            _render_table(
                "Table 4 — Part C5: Empirical Means & Variances (10^5 trials, M=8)",
                ["i", "p_i", "M·p_i", "RWS Mean", "SUS Mean", "Theo. RWS Var", "RWS Var", "Theo. SUS Var", "SUS Var", "SUS [min, max]"],
                body,
            )
        )

    # 5. Part D2 Decomposition
    p = tbl_in / "part_d_d2_decomposition.csv"
    rows = _read_csv(p)
    if rows is None:
        sections.append(_pending_block("Table 5 — Part D2: Signal–Noise Decomposition (S1, 30 runs)", p))
    else:
        body = [
            [
                r["problem"],
                f"{float(r['beta']):g}",
                r["selector"],
                f"{float(r['mean_I_med']):.3f} ({float(r['mean_I_iqr']):.3f})",
                f"{float(r['mean_I_mean']):.3f} ± {float(r['mean_I_std']):.3f}",
                f"{float(r['across_gen_var_I_mean']):.4f}",
                f"{float(r['final_div_med']):.3f} ({float(r['final_div_iqr']):.3f})",
                f"{float(r['final_div_mean']):.3f} ± {float(r['final_div_std']):.3f}",
            ]
            for r in rows
        ]
        sections.append(
            _render_table(
                "Table 5 — Part D2: Selection Intensity I(t) & Diversity (S1, 30 runs)",
                ["Problem", "β", "Sel.", "I(t) Med (IQR)", "I(t) Mean ± Std", "Var_gen(I) Mean", "Final Div Med (IQR)", "Final Div Mean ± Std"],
                body,
            )
        )

    # 6. Part D3 Optimal beta*
    p = tbl_in / "part_d_d3_opt_beta.csv"
    rows = _read_csv(p)
    if rows is None:
        sections.append(_pending_block("Table 6 — Part D3: Optimal Fixed β* Across S1–S3 (30 runs)", p))
    else:
        lookup = {(r["problem"], r["selector"], r["level"]): r for r in rows}
        probs = list(dict.fromkeys(r["problem"] for r in rows))
        sels = list(dict.fromkeys(r["selector"] for r in rows))
        body = []
        for prob in probs:
            is_nq = prob == "nqueens_32"
            for sel in sels:
                line = [prob, sel]
                for lv in ("S1", "S2", "S3"):
                    rec = lookup.get((prob, sel, lv))
                    line.append("—" if rec is None else f"{float(rec['beta_opt']):g} ({_fmt(rec['median_error'], is_nq)})")
                body.append(line)
        sections.append(
            _render_table(
                "Table 6 — Part D3: Optimal Fixed β* (Median Final Error) Across S1–S3 (30 runs)",
                ["Problem", "Sel.", "S1 β* (Med.)", "S2 β* (Med.)", "S3 β* (Med.)"],
                body,
            )
        )

    # 7. Part D4 Controllers Summary
    p = tbl_in / "part_d_d4_controllers_summary.csv"
    rows = _read_csv(p)
    if rows is None:
        sections.append(_pending_block("Table 7 — Part D4: Controllers H1, H2, G Across S1–S3 (30 runs)", p))
    else:
        body = []
        for r in rows:
            is_nq = r["problem"] == "nqueens_32"
            body.append(
                [
                    r["problem"],
                    r["level"],
                    r["selector"],
                    r["controller"],
                    _fmt(r["median"], is_nq),
                    _fmt(r["iqr"], is_nq),
                    f"{_fmt(r['mean'], is_nq)} ± {_fmt(r['std'], is_nq)}",
                    f"{100.0 * float(r['success_rate']):.0f}%",
                ]
            )
        sections.append(
            _render_table(
                "Table 7 — Part D4: Controller Performance (30 runs, S1–S3)",
                ["Problem", "Level", "Sel.", "Ctrl", "Median", "IQR", "Mean ± Std", "Success"],
                body,
            )
        )

    # 8. Part D5 Restarts Summary
    p = tbl_in / "part_d_d5_summary.csv"
    rows = _read_csv(p)
    if rows is None:
        sections.append(_pending_block("Table 8 — Part D5: 1×2500 vs. 5×500 Restarts (30 runs)", p))
    else:
        body = []
        for r in rows:
            is_nq = r["problem"] == "nqueens_32"
            body.append(
                [
                    r["problem"],
                    r["role"],
                    f"{r['controller']} ({r['selector']})",
                    r["scheme"],
                    f"{_fmt(r['median'], is_nq)} ({_fmt(r['iqr'], is_nq)})",
                    f"{_fmt(r['mean'], is_nq)} ± {_fmt(r['std'], is_nq)}",
                    f"{100.0 * float(r['success_rate']):.0f}%",
                    f"{float(r['mean_evals']):.0f}",
                ]
            )
        sections.append(
            _render_table(
                "Table 8 — Part D5: Single Large Population (1×2500) vs. Restarts (5×500) (30 runs)",
                ["Problem", "Role", "Config", "Scheme", "Median (IQR)", "Mean ± Std", "Success", "Mean Evals"],
                body,
            )
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>EC Homework 2 — Word-Ready Tables</title>
<style>
  body {{ font-family: Calibri, Arial, sans-serif; margin: 24px; color: #111; }}
  h1 {{ font-size: 18pt; margin-bottom: 4px; }}
  h2 {{ font-size: 12pt; margin-top: 22px; margin-bottom: 6px; }}
  p.note {{ color: #444; font-size: 10pt; }}
  p.pending {{ color: #8a4b00; font-style: italic; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 9.5pt; margin-bottom: 12px; }}
  th, td {{ border: 1px solid #999; padding: 4px 6px; text-align: center; }}
  th {{ background: #e9eef5; font-weight: bold; }}
  td:first-child {{ text-align: left; }}
</style>
</head>
<body>
<h1>Evolutionary Computation — Homework 2 (Tables for Word)</h1>
<p class="note">Generated directly from <code>results/tables/*.csv</code>. Open this file in Microsoft Word or copy-paste each table into your report. Insert figures from <code>results/figures/*.png</code>.</p>
{''.join(sections)}
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    print(f"Saved Word-ready tables to: {out_html.resolve()}")
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Word-ready HTML tables from real CSVs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-html", type=Path, default=Path("report/word_tables.html"))
    args = parser.parse_args()
    build_word_tables(args.results_dir, args.out_html)


if __name__ == "__main__":
    main()