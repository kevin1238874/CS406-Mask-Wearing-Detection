"""Lint the report sources and package only the files needed by Overleaf."""

import re
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
ARCHIVE = ROOT / "CS406_Lab05_MaskWearingDetection_Overleaf.zip"

COMMAND = re.compile(r"\\(?:[a-zA-Z@]+|[^\n])")
BIB_HEADER = re.compile(r"(?m)^[ \t]*@([A-Za-z]+)\s*([({])\s*")
KEY = re.compile(r"[A-Za-z0-9:_.+-]+")
PATH = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
MATH_ENVIRONMENTS = {
    "math", "displaymath", "equation", "align", "alignat", "flalign",
    "gather", "multline", "eqnarray",
}
VERBATIM_ENVIRONMENTS = {"verbatim", "verbatim*", "Verbatim", "lstlisting", "minted"}
REF_COMMANDS = {"ref", "pageref", "eqref", "autoref"}
RESOURCE_COMMANDS = {"input", "include", "includegraphics", "bibliography"}


class PreflightError(ValueError):
    """A report source cannot be packaged as a self-contained project."""


class Source:
    def __init__(self, path):
        self.path = path
        self.text = path.read_text(encoding="utf-8-sig")

    def fail(self, position, message):
        line = self.text.count("\n", 0, position) + 1
        raise PreflightError(f"{self.path}:{line}: {message}")

    def skip_comment(self, index):
        end = self.text.find("\n", index)
        return len(self.text) if end == -1 else end + 1

    def skip_space(self, index):
        while index < len(self.text):
            if self.text[index] == "%":
                index = self.skip_comment(index)
            elif self.text[index].isspace():
                index += 1
            else:
                break
        return index

    def group(self, start, opener="{", *, literal=False):
        """Read a command argument or BibTeX entry with nested groups."""
        if self.text[start:start + 1] != opener:
            self.fail(start, f"Expected {opener!r} argument")
        closer = {"{": "}", "[": "]", "(": ")"}[opener]
        expected = [closer]
        index = start + 1
        spans = []
        content_start = index
        while index < len(self.text):
            char = self.text[index]
            if char == expected[-1]:
                expected.pop()
                if not expected:
                    spans.append(self.text[content_start:index])
                    return "".join(spans).strip(), index + 1
            elif char == "{":
                expected.append("}")
            elif char == "[" and expected[-1] == "]":
                expected.append("]")
            elif char == "}":
                self.fail(index, "Unmatched closing brace in argument")
            elif char == "%" and not literal:
                spans.append(self.text[content_start:index])
                index = self.skip_comment(index)
                content_start = index
                continue
            elif char == "\\":
                command = COMMAND.match(self.text, index)
                if command:
                    index = command.end()
                    continue
            index += 1
        self.fail(start, f"Unclosed {opener!r} group (expected {closer!r})")

    def verb(self, index):
        if self.text[index:index + 1] == "*":
            index += 1
        delimiter = self.text[index:index + 1]
        if not delimiter or delimiter.isspace():
            self.fail(index, "Missing verbatim delimiter")
        end = self.text.find(delimiter, index + 1)
        if end == -1 or "\n" in self.text[index:end]:
            self.fail(index, "Unclosed inline verbatim")
        return end + 1

    def scan(self):
        """Yield structural commands while checking the surrounding TeX."""
        braces, environments = [], []
        math_end = None
        index = 0
        while index < len(self.text):
            char = self.text[index]
            start = index
            index += 1
            if char == "%":
                index = self.skip_comment(start)
            elif char == "{":
                braces.append(start)
            elif char == "}":
                if not braces:
                    self.fail(start, "Unmatched closing brace")
                braces.pop()
            elif char == "$":
                token = "$"
                if self.text[index:index + 1] == "$":
                    token = "$$"
                    index += 1
                if math_end not in {None, token}:
                    self.fail(start, f"Expected math delimiter {math_end!r}, got {token!r}")
                math_end = token if math_end is None else None
            elif char == "_":
                if math_end is None and not any(
                    name.rstrip("*") in MATH_ENVIRONMENTS for name, _ in environments
                ):
                    self.fail(start, r"Unescaped underscore (use \_ in text, including \texttt)")
            elif char == "\\":
                match = COMMAND.match(self.text, start)
                if not match:
                    continue
                command, index = match[0][1:], match.end()
                if command in {"(", "["}:
                    if math_end is not None:
                        self.fail(start, "Nested math delimiter")
                    math_end = {"(": ")", "[": "]"}[command]
                elif command in {")", "]"}:
                    if math_end != command:
                        self.fail(start, f"Unexpected math delimiter {command!r}")
                    math_end = None
                elif command == "verb":
                    index = self.verb(index)
                elif command in {"begin", "end"}:
                    name, index = self.group(self.skip_space(index))
                    if command == "end":
                        if not environments or environments[-1][0] != name:
                            expected = environments[-1][0] if environments else "no open environment"
                            self.fail(start, f"Unexpected end of {name!r}; expected {expected!r}")
                        environments.pop()
                    elif name in VERBATIM_ENVIRONMENTS:
                        end = re.compile(rf"(?m)^[ \t]*\\end\{{{re.escape(name)}\}}[ \t]*$").search(
                            self.text, index
                        )
                        if not end:
                            self.fail(start, f"Unclosed {name!r} environment")
                        index = end.end()
                    else:
                        environments.append((name, start))
                elif command in RESOURCE_COMMANDS | REF_COMMANDS | {
                    "label", "cite", "url", "href", "path", "usepackage",
                }:
                    if self.text[index:index + 1] == "*":
                        index += 1
                    index = self.skip_space(index)
                    for _ in range(2 if command == "cite" else 1):
                        if command not in {"cite", "includegraphics", "usepackage"} or self.text[index:index + 1] != "[":
                            break
                        _, index = self.group(index, "[")
                        index = self.skip_space(index)
                    value, index = self.group(index, literal=command in {"url", "href", "path"})
                    if command not in {"url", "href", "path"}:
                        yield command, value, start
        if braces:
            self.fail(braces[-1], "Unclosed opening brace")
        if environments:
            name, position = environments[-1]
            self.fail(position, f"Unclosed {name!r} environment")
        if math_end is not None:
            self.fail(len(self.text), f"Unclosed math (expected {math_end!r})")


def bibliography_keys(source):
    # BibTeX entry delimiters are checked as well as braces and TeX in fields.
    for _ in source.scan():
        pass
    keys = set()
    end = 0
    for header in BIB_HEADER.finditer(source.text):
        if header.start() < end:
            continue
        entry, end = source.group(header.start(2), header[2])
        if header[1].lower() in {"comment", "preamble", "string"}:
            continue
        key, separator, _ = entry.partition(",")
        key = key.strip()
        if not separator or not KEY.fullmatch(key):
            source.fail(header.start(), "Invalid BibTeX entry key")
        if key in keys:
            source.fail(header.start(), f"Duplicate BibTeX key {key!r}")
        keys.add(key)
    return keys


def exact_file(report_dir, value, extensions, source, position):
    relative = PurePosixPath(value)
    if not PATH.fullmatch(value) or ".." in relative.parts or relative.as_posix() != value:
        source.fail(position, f"Expected a project-relative file path, got {value!r}")
    if relative.suffix not in extensions:
        source.fail(position, f"Expected {' or '.join(extensions)} file, got {value!r}")
    current = report_dir
    for part in relative.parts:
        if not current.is_dir() or part not in {child.name for child in current.iterdir()}:
            source.fail(position, f"Missing file with exact case: {value!r}")
        current = current / part
    if not current.is_file() or not current.resolve().is_relative_to(report_dir.resolve()):
        source.fail(position, f"Expected a file inside the report: {value!r}")
    return value


def lint_report(report_dir=REPORT):
    """Return the verified archive paths, relative to the project root."""
    main = Source(report_dir / "main.tex")
    bib = Source(report_dir / "references.bib")
    labels, references, citations = set(), [], []
    active, checked = set(), set()
    files = {"main.tex", "references.bib"}
    cite_keys = bibliography_keys(bib)

    def visit(path, source):
        active.add(path)
        for command, value, position in source.scan():
            if command == "label":
                if not KEY.fullmatch(value) or value in labels:
                    source.fail(position, f"Invalid or duplicate label {value!r}")
                labels.add(value)
            elif command in REF_COMMANDS:
                references.append((source, position, value))
            elif command == "cite":
                citations.extend((source, position, key.strip()) for key in value.split(","))
            elif command == "usepackage":
                if "lastpage" in (name.strip() for name in value.split(",")):
                    if "LastPage" in labels:
                        source.fail(position, "Duplicate label 'LastPage'")
                    labels.add("LastPage")
            else:
                suffix = {"bibliography": ".bib", "includegraphics": "", "input": ".tex", "include": ".tex"}[command]
                if not PurePosixPath(value).suffix:
                    value += suffix
                allowed = (".png", ".jpg") if command == "includegraphics" else (suffix,)
                target = exact_file(report_dir, value, allowed, source, position)
                files.add(target)
                if command == "bibliography" and target != "references.bib":
                    source.fail(position, "Use the project's references.bib")
                if command in {"input", "include"}:
                    if target in active:
                        source.fail(position, f"Cyclic LaTeX input {target!r}")
                    if target not in checked:
                        visit(target, Source(report_dir / target))
        active.remove(path)
        checked.add(path)

    visit("main.tex", main)
    for calls, known, kind in ((references, labels, "reference"), (citations, cite_keys, "citation")):
        for source, position, key in calls:
            if key not in known:
                source.fail(position, f"Unresolved {kind} {key!r}")
    return sorted(files)


def build_archive(report_dir=REPORT, archive=ARCHIVE):
    files = lint_report(report_dir)
    with NamedTemporaryFile(dir=archive.parent, suffix=".zip", delete=False) as handle:
        staged = Path(handle.name)
    try:
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as package:
            for relative in files:
                package.write(report_dir / relative, arcname=relative)
        staged.replace(archive)
    finally:
        staged.unlink(missing_ok=True)
    return archive


def main():
    try:
        archive = build_archive()
    except (OSError, PreflightError) as error:
        raise SystemExit(f"LaTeX preflight failed: {error}") from error
    print(f"LaTeX preflight passed. Overleaf project: {archive}")


if __name__ == "__main__":
    main()
