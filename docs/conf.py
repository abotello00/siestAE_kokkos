"""Sphinx configuration for siesta_kokkos multi-layer documentation."""

from __future__ import annotations

import importlib.util
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(DOCS_DIR))

project = "siesta_kokkos"
author = "siesta_kokkos contributors"
release = "0.1.0"

html_title = f"siesta_kokkos {release}"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]
# Tutorials are executed notebooks (``make tutorials``); myst-nb renders them with their stored output.
HAS_MYST_NB = importlib.util.find_spec("myst_nb") is not None
if HAS_MYST_NB:
    extensions.append("myst_nb")
    nb_execution_mode = "off"
    myst_enable_extensions = ["dollarmath", "amsmath"]

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_ivar = True
napoleon_custom_sections = [
    ("Theory", "returns_style"),
    ("Algorithm", "returns_style"),
    ("Invariants", "returns_style"),
    ("SIESTA/AE Mapping", "returns_style"),
]

autodoc_mock_imports = [
    m for m in ("numpy", "scipy", "spglib", "pyscf", "dftd3", "mcp")
    if importlib.util.find_spec(m) is None
]
autodoc_default_options = {
    "undoc-members": False,
    "show-inheritance": True,
}
autosummary_generate = False

exclude_patterns = [
    "_build",
    "_doxygen",
    "theory/*.md",
    "architecture/*.mmd",
    "design/*",
    "tutorials/*.py",
    "tutorials/work",
    "**/.ipynb_checkpoints",
]
if not HAS_MYST_NB:
    exclude_patterns.append("tutorials/*.ipynb")
html_static_path = ["_static"]
html_css_files = ["custom.css"]
if importlib.util.find_spec("sphinx_immaterial") is not None:
    extensions.append("sphinx_immaterial")
    html_theme = "sphinx_immaterial"
    html_theme_options = {
        "font": False,
        "globaltoc_collapse": True,
        "features": [
            "navigation.tabs",
            "navigation.tabs.sticky",
            "navigation.sections",
            "navigation.top",
            "navigation.tracking",
            "toc.follow",
            "content.code.copy",
            "search.highlight",
        ],
        "palette": [
            {
                "media": "(prefers-color-scheme: light)",
                "scheme": "default",
                "primary": "indigo",
                "accent": "deep-purple",
                "toggle": {"icon": "material/weather-night", "name": "Dark mode"},
            },
            {
                "media": "(prefers-color-scheme: dark)",
                "scheme": "slate",
                "primary": "indigo",
                "accent": "deep-purple",
                "toggle": {"icon": "material/weather-sunny", "name": "Light mode"},
            },
        ],
    }
else:
    html_theme = "alabaster"
nitpicky = False


# Characters docutils accepts right before an inline start-string / right after an end-string.
_RST_BEFORE_OK = set(" \t'\"([{<-/:")
_RST_AFTER_OK = set(" \t-.,:;!?\\/'\")]}>")
# Markdown inline code (single backticks, not RST ``literals``), inline $math$, [text](url) links.
_MD_INLINE = re.compile(
    r"(?<!`)`(?P<code>[^`\n]+)`(?!`)|``[^`\n]+``|\$(?P<math>[^$\n]+?)\$|\[(?P<ltext>[^\]\n]+)\]\((?P<lurl>[^)\s]+)\)"
)


def _md_inline_to_rst(line: str) -> str:
    """Convert the inline Markdown of one line: code spans, ``$math$`` and links.

    Code spans are converted first, so a ``$`` inside code is not taken for math. A role or literal
    that touches a word character gets an escaped space (``\\ ``), which docutils requires and
    removes from the output.
    """
    parts: list[str] = []
    pos = 0
    for m in _MD_INLINE.finditer(line):
        parts.append(line[pos : m.start()])
        if m.group("code") is not None:
            rst = f"``{m.group('code')}``"
        elif m.group("math") is not None:
            rst = f":math:`{m.group('math')}`"
        elif m.group("ltext") is not None:
            rst = f"`{m.group('ltext')} <{m.group('lurl')}>`__"
        else:
            rst = m.group(0)
        before = line[m.start() - 1] if m.start() > 0 else " "
        after = line[m.end()] if m.end() < len(line) else " "
        if before not in _RST_BEFORE_OK:
            rst = "\\ " + rst
        if after not in _RST_AFTER_OK:
            rst += "\\ "
        parts.append(rst)
        pos = m.end()
    parts.append(line[pos:])
    return "".join(parts)


def _md_to_rst(text: str) -> str:
    """Convert theory/log Markdown with $...$ / $$...$$ math into clean RST.

    Directives (math, code) and headings start after a blank line: right after a paragraph line,
    docutils would read ``.. math::`` as paragraph text and the equation as a literal block.
    """
    out: list[str] = []

    def _new_block() -> None:
        if out and out[-1].strip():
            out.append("")

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            lang = line[3:].strip() or "text"
            _new_block()
            out.append(f".. code-block:: {lang}")
            out.append("")
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                out.append("   " + lines[i])
                i += 1
            out.append("")
            i += 1
            continue
        if line.strip().startswith("$$") and line.strip().endswith("$$") and len(line.strip()) > 4:
            expr = line.strip()[2:-2].strip()
            _new_block()
            out.extend([".. math::", "", f"   {expr}", ""])
            i += 1
            continue
        if line.strip() == "$$":
            i += 1
            math_lines: list[str] = []
            while i < len(lines) and lines[i].strip() != "$$":
                math_lines.append("   " + lines[i])
                i += 1
            _new_block()
            out.extend([".. math::", "", *math_lines, ""])
            i += 1
            continue
        if line.startswith("# "):
            title = _md_inline_to_rst(line[2:].strip())
            _new_block()
            out.extend([title, "=" * len(title), ""])
            i += 1
            continue
        if line.startswith("## "):
            title = _md_inline_to_rst(line[3:].strip())
            _new_block()
            out.extend([title, "-" * len(title), ""])
            i += 1
            continue
        if line.startswith("### "):
            title = _md_inline_to_rst(line[4:].strip())
            _new_block()
            out.extend([title, "^" * len(title), ""])
            i += 1
            continue
        stripped_l = line.lstrip(" ")
        indent_l = len(line) - len(stripped_l)
        if (stripped_l.startswith("- ") or stripped_l.startswith("* ")) and out:
            prev = out[-1]
            prev_s = prev.lstrip(" ")
            prev_indent = len(prev) - len(prev_s)
            if (prev_s.startswith("- ") or prev_s.startswith("* ")) and indent_l > prev_indent:
                out.append("")
        out.append(_md_inline_to_rst(line))
        i += 1
    return "\n".join(out) + "\n"


def _doxy_elem_to_rst(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    parts: list[str] = []

    def _walk(node: ET.Element, is_root: bool = False) -> None:
        if node.tag == "formula":
            raw = (node.text or "").strip()
            if raw.startswith("$") and raw.endswith("$") and len(raw) > 2:
                parts.append(f" :math:`{raw[1:-1]}` ")
            elif raw.startswith("\\[") and raw.endswith("\\]"):
                parts.append(f" :math:`{raw[2:-2].strip()}` ")
            elif raw:
                parts.append(raw)
        elif node.tag == "computeroutput":
            txt = " ".join("".join(node.itertext()).split())
            if txt:
                parts.append(f" ``{txt}`` ")
        elif node.tag == "simplesect":
            title_el = node.find("title")
            title_txt = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
            if title_txt:
                parts.append(f" **{title_txt}:** ")
            for child in node:
                if child is not title_el:
                    _walk(child, False)
        elif node.tag == "parameterlist":
            parts.append(" **Parameters:** ")
            for item in node.findall("parameteritem"):
                pnames = ", ".join(
                    " ".join("".join(pn.itertext()).split())
                    for pn in item.findall(".//parametername")
                )
                pd_el = item.find("parameterdescription")
                pdesc = _doxy_elem_to_rst(pd_el) if pd_el is not None else ""
                if pnames:
                    parts.append(f" ``{pnames}`` ({pdesc}); ")
        else:
            if node.text:
                parts.append(node.text)
            for child in node:
                _walk(child, False)
        if not is_root and node.tail:
            parts.append(node.tail)

    _walk(elem, True)
    return " ".join("".join(parts).split())


# C++ API pages: one per engine module (namespace siesta_kokkos::<module>), in the order of a calculation.
CPP_MODULES = [
    ("core", "Core types, Kokkos context and math utilities"),
    ("io", "Case and observables JSON"),
    ("species", "Radial solver, basis generation and basis optimisation"),
    ("integrals", "Neighbour list and two-centre integrals"),
    ("symmetry", "Space and magnetic groups, symmetrisation"),
    ("grid", "Becke grids and grid kernels"),
    ("hartree", "Multipole Hartree solver and Ewald sums"),
    ("xc", "Exchange-correlation and dispersion"),
    ("scf", "Eigensolver, mixers, controller and SCF driver"),
    ("observables", "Forces and stress"),
]

_ARCH_INTRO = (
    "Diagrams generated by the knowledge graph (``kg/build_kg.py``) from the sources, the theory pages and the "
    "test results. They are Mermaid text; paste them into any Mermaid renderer to draw them."
)


def _cpp_compound_rst(comp: ET.Element, out: list[str]) -> None:
    kind = comp.get("kind", "")
    cname = comp.findtext("compoundname", "")
    header = f"{kind} ``{cname}``" if kind != "namespace" else f"Functions and constants in ``{cname}``"
    out.extend([header, "^" * len(header), ""])
    brief = _doxy_elem_to_rst(comp.find("briefdescription"))
    detail = _doxy_elem_to_rst(comp.find("detaileddescription"))
    if brief:
        out.extend([brief, ""])
    if detail:
        out.extend([detail, ""])
    for mem in comp.iter("memberdef"):
        mname = mem.findtext("name", "")
        if not mname or mname.startswith("_") or mem.get("prot", "public") != "public":
            continue
        sig = ((mem.findtext("definition", "") or mname) + (mem.findtext("argsstring", "") or "")).strip()
        mbrief = _doxy_elem_to_rst(mem.find("briefdescription"))
        mdetail = _doxy_elem_to_rst(mem.find("detaileddescription"))
        out.append(f"- ``{sig}``: {mbrief}")
        if mdetail:
            out.append(f"  {mdetail}")
    out.append("")


def _sync_generated_rst() -> None:
    gen_dir = DOCS_DIR / "_generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("architecture_index", "cpp_api", "python_api", "theory_index"):  # pages of the old layout
        (gen_dir / f"{stale}.rst").unlink(missing_ok=True)

    # 1. Theory pages (listed by the hand-written docs/theory/index.rst)
    for md in sorted((DOCS_DIR / "theory").glob("*.md")):
        (gen_dir / f"theory_{md.stem}.rst").write_text(_md_to_rst(md.read_text(encoding="utf-8")), encoding="utf-8")

    # 2. Development pages: diagrams, project status and logs, one page each
    arch_lines = ["Architecture diagrams", "=====================", "", _ARCH_INTRO, ""]
    arch_dir = DOCS_DIR / "architecture"
    for mmd in sorted(arch_dir.glob("*.mmd")) if arch_dir.is_dir() else []:
        title = mmd.stem.replace("_", " ").title()
        arch_lines.extend([title, "-" * len(title), "", ".. code-block:: text", ""])
        arch_lines.extend("   " + ml for ml in mmd.read_text(encoding="utf-8").splitlines())
        arch_lines.append("")
    (gen_dir / "dev_architecture.rst").write_text("\n".join(arch_lines), encoding="utf-8")
    for name, log_path in (
        ("dev_status", REPO_ROOT / "MEMORY.md"),
        ("dev_decisions", REPO_ROOT / "logs" / "DECISIONS.md"),
        ("dev_work_log", REPO_ROOT / "logs" / "WORK_LOG.md"),
    ):
        body = _md_to_rst(log_path.read_text(encoding="utf-8")) if log_path.is_file() else f"{name}\n{'=' * len(name)}\n"
        (gen_dir / f"{name}.rst").write_text(body, encoding="utf-8")
    # The performance ledger has Markdown tables: render it with MyST when available.
    ledger = DOCS_DIR / "design" / "known_bottlenecks.md"
    (gen_dir / "dev_bottlenecks.rst").unlink(missing_ok=True)
    (gen_dir / "dev_bottlenecks.md").unlink(missing_ok=True)
    if HAS_MYST_NB and ledger.is_file():
        (gen_dir / "dev_bottlenecks.md").write_text(ledger.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        lines = ["Performance ledger", "==================", "", ".. code-block:: markdown", ""]
        lines += ["   " + ln for ln in (ledger.read_text(encoding="utf-8").splitlines() if ledger.is_file() else [])]
        (gen_dir / "dev_bottlenecks.rst").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Python API of the development tooling (siesta_kokkos_tools, kg); the user package siesta_kokkos is
    #    documented by the hand-written docs/api/python.rst.
    py_mods: list[tuple[str, bool]] = []
    for base_dir in (REPO_ROOT / "python" / "siesta_kokkos_tools", REPO_ROOT / "kg"):
        if not base_dir.is_dir():
            continue
        root_for_rel = REPO_ROOT / "python" if "python" in base_dir.parts else REPO_ROOT
        for py_file in sorted(base_dir.rglob("*.py")):
            parts = list(py_file.relative_to(root_for_rel).with_suffix("").parts)
            is_init = parts[-1] == "__init__"
            if is_init:
                parts = parts[:-1]
            mod_name = ".".join(parts)
            if mod_name and not any(m == mod_name for m, _ in py_mods):
                py_mods.append((mod_name, is_init))
    py_api = ["Development tooling API", "=======================", "",
              "Reference fixtures, the external-reference parity helpers and the knowledge graph.", ""]
    for mod, is_init in py_mods:
        py_api.extend([mod, "-" * len(mod), "", f".. automodule:: {mod}", ""])
        if not is_init:
            py_api.extend(["   :members:", "   :undoc-members:", ""])
    (gen_dir / "dev_tools_api.rst").write_text("\n".join(py_api), encoding="utf-8")

    # 4. C++ API: one fragment per engine module, from the Doxygen XML (namespaces, classes, structs)
    api_dir = gen_dir / "api"
    api_dir.mkdir(parents=True, exist_ok=True)
    per_module: dict[str, list[str]] = {m: [] for m, _ in CPP_MODULES}
    xml_dir = DOCS_DIR / "_doxygen" / "xml"
    if xml_dir.is_dir():
        for xf in sorted(xml_dir.glob("*.xml")):
            if xf.name in ("index.xml", "Doxyfile.xml"):
                continue
            for comp in ET.parse(xf).getroot().iter("compounddef"):
                kind = comp.get("kind", "")
                cname = comp.findtext("compoundname", "")
                if kind not in ("namespace", "class", "struct") or not cname.startswith("siesta_kokkos::"):
                    continue
                parts = cname.split("::")
                module = parts[1] if len(parts) > 1 else "core"
                if module not in per_module or "detail" in parts:
                    continue
                _cpp_compound_rst(comp, per_module[module])
    for module, title in CPP_MODULES:
        page = [f"``siesta_kokkos::{module}``: {title}", "=" * (len(module) + len(title) + 21), ""]
        page += per_module[module] or ["(Run ``doxygen docs/Doxyfile`` to generate this page.)", ""]
        (api_dir / f"cpp_{module}.rst").write_text("\n".join(page), encoding="utf-8")


_sync_generated_rst()
