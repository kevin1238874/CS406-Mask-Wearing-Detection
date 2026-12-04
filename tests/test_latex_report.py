from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.build_overleaf_zip import REPORT, PreflightError, build_archive, lint_report
from scripts.make_report_tables import render_tables


def write_project(directory, tex, bib="@misc{source, title={Source}}\n"):
    (directory / "main.tex").write_text(tex, encoding="utf-8")
    (directory / "references.bib").write_text(bib, encoding="utf-8")
    return directory


def test_linter_accepts_math_verbatim_and_exact_resource_names(tmp_path):
    project = write_project(tmp_path, r"""
\begin{document}
% \begin{ignored} unclosed_{
\texttt{with\_mask}, \(c_x\), $y_i$, \verb|a_b{}|
\begin{equation}
z_i = x_i + y_i
\end{equation}
\begin{verbatim}
\ref{missing_label} a_b{
\end{verbatim}
\url{https://example.org/a_b%20c}
\input{tables/example_data.tex}
\includegraphics[width=0.9\linewidth]{figures/sample_image.png}
\ref{tab:sample_data}
\cite[Section 1]{source}
\bibliography{references}
\end{document}
""")
    (project / "tables").mkdir()
    (project / "tables" / "example_data.tex").write_text(
        r"\label{tab:sample_data}", encoding="utf-8"
    )
    (project / "figures").mkdir()
    (project / "figures" / "sample_image.png").touch()
    assert lint_report(project) == [
        "figures/sample_image.png", "main.tex", "references.bib", "tables/example_data.tex",
    ]


def test_linter_resolves_lastpage_from_package(tmp_path):
    project = write_project(tmp_path, r"\usepackage[option]{fancyhdr, lastpage}\pageref{LastPage}")
    assert lint_report(project) == ["main.tex", "references.bib"]


@pytest.mark.parametrize(("body", "error"), [
    ("raw_name", "Unescaped underscore"),
    (r"\texttt{raw_name}", "Unescaped underscore"),
    (r"\textbf{unclosed", "Unclosed opening brace"),
    (r"unopened}", "Unmatched closing brace"),
    (r"\begin{table}\end{figure}", "Unexpected end"),
    (r"\begin{figure}", "Unclosed 'figure'"),
    (r"\(a_b", "Unclosed math"),
    (r"\ref{fig:missing}", "Unresolved reference"),
    (r"\pageref{LastPage}", "Unresolved reference"),
    (r"\cite{source, absent}", "Unresolved citation"),
    (r"\label{twice}\label{twice}", "duplicate label"),
    (r"\includegraphics{figures/Sample.png}", "Missing file with exact case"),
    (r"\includegraphics{figures/absent.png}", "Missing file with exact case"),
    (r"\includegraphics{../Sample.png}", "project-relative"),
    (r"\input{loop.tex}", "Cyclic LaTeX input"),
])
def test_linter_rejects_invalid_latex(tmp_path, body, error):
    project = write_project(tmp_path, body)
    (project / "figures").mkdir()
    (project / "figures" / "sample.png").touch()
    (project / "loop.tex").write_text(r"\input{main.tex}", encoding="utf-8")
    with pytest.raises(PreflightError, match=error):
        lint_report(project)


@pytest.mark.parametrize(("bib", "error"), [
    ("@misc{source, title={Broken}\n", "Unclosed opening brace"),
    ("@misc(source, title={Broken}\n", r"Unclosed '\(' group"),
    ("@misc{source, title={raw_title}}\n", "Unescaped underscore"),
    ("@misc{source, title={A}}\n@misc{source, title={B}}\n", "Duplicate BibTeX key"),
])
def test_linter_checks_bibliography(tmp_path, bib, error):
    project = write_project(tmp_path, r"\cite{source}", bib)
    with pytest.raises(PreflightError, match=error):
        lint_report(project)


def test_generated_tables_match_manifests():
    for name, body in render_tables().items():
        source = (REPORT / "tables" / name).read_text(encoding="utf-8")
        assert source.split("\n", 1)[1] == body + "\n"


def test_overleaf_archive_is_self_contained(tmp_path):
    archive = build_archive(REPORT, tmp_path / "overleaf.zip")
    expected = {"main.tex", "references.bib", "logoUIT.png"}
    expected.update(p.relative_to(REPORT).as_posix() for p in REPORT.glob("figures/fig0[1-8]_*.png"))
    expected.add("figures/fig06_unseen_external_predictions.jpg")
    expected.update(f"tables/{name}" for name in render_tables())
    assert sum(path.startswith("figures/") for path in expected) == 8
    with ZipFile(archive) as package:
        assert set(package.namelist()) == expected
        assert package.testzip() is None
        for path in expected:
            assert package.read(path) == (REPORT / Path(path)).read_bytes()
