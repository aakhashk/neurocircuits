import pytest
from circuit_council.sim.schematic import check_code, labels_match, render_schematic, sandbox_available

GOOD = """
d += elm.SourceSin().up().label('VIN')
d += elm.Resistor().right().label('R1 1k')
d += elm.Capacitor().down().label('C1 100n')
d += elm.Ground()
"""


def test_render_ok(tmp_path):
    r = render_schematic(GOOD, tmp_path / "a.svg")
    assert r.ok and (tmp_path / "a.svg").read_text().startswith("<svg") and r.labels == ["VIN", "R1 1k", "C1 100n"]
    assert labels_match(r.labels, ["VIN", "R1", "C1", "X1"]) == ["X1"]


def test_anchors_and_ics_still_draw(tmp_path):
    code = """op = d.add(elm.Opamp(leads=True).anchor('in1').right().label('X1'))
d += elm.Line().at(op.out).right().length(1).label('out', 'right')
d += elm.Resistor().at(op.out).down().label('Rf')
d += elm.Line().left().tox(op.in2)
ic = d.add(elm.Ic(pins=[elm.IcPin(name='OUT', side='right')]).at(d.here).label('U1'))
d += elm.Resistor().at(ic.OUT).right().label('R2')
"""
    assert check_code(code) is None
    assert render_schematic(code, tmp_path / "b.svg").ok


def test_sandbox_rejects():
    assert "Import" in check_code("import os\n")
    assert "unknown name" in check_code("open('x')\n")
    assert "__class__" in check_code("d.__class__\n")
    assert "FunctionDef" in check_code("def f():\n    pass\n")
    assert "syntax" in check_code("d += (\n")
    assert check_code("for i in range(3):\n    d += elm.Resistor().label(str(i))\n") is None
    assert "save" in check_code("d.save('/tmp/x.svg')\n")
    assert "file=" in check_code("d = Drawing(file='/tmp/x.svg')\n")
    assert "format" in check_code("d += elm.Resistor().label('{0.__class__}'.format(d))\n")


@pytest.mark.parametrize("code", [
    "schemdraw.backends.svg.os.system('id')\n",                 # the real module is never in scope
    "x = schemdraw\n",
    "elm.cables.os.system('id')\n",                             # elm.<submodule> is not an element
    "elm.lines.math.pi\n",
    "d += elm.Resistor().label(str(elm.style))\n",
    "x = elm\nx.cables\n",                                      # no aliasing elm
    "r = elm.Resistor\nr()\n",                                  # no calling an assigned name
    "f = len\n",                                                # builtins are called, never passed around
    "len = 3\n",                                                # nor reassigned
    "d += elm.Resistor().label(max([1, 2], key=d.add))\n",      # no callables smuggled in through key=
    "r = elm.Resistor()\nr.segments = []\n",                    # no attribute assignment
    "d += elm.ElementImage('/etc/passwd')\n",                   # elements that read files are not offered
    "d += elm.Resistor().label(d.elements.copy())\n",           # only drawing methods may be called
    "x = (d.elements)[0].transform.theta\n",                    # attributes of expressions are not anchors
    "d += elm.Resistor(**{'a': 1})\n",
    "d += elm.Nope()\n",
])  # fmt: skip
def test_sandbox_rejects_module_and_attribute_chains(code):
    assert check_code(code) is not None, code


def test_render_errors(tmp_path):
    assert not render_schematic("d = 3\n", tmp_path / "b.svg").ok
    r = render_schematic("d += elm.Nope()\n", tmp_path / "c.svg")
    assert not r.ok and "not a schemdraw element" in (r.error or "")


@pytest.mark.skipif(not sandbox_available(), reason="sandbox-exec is macOS only")
def test_child_profile_blocks_processes_network_and_stray_writes(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from circuit_council.sim.schematic import _sandbox_profile

    out = tmp_path / "out"
    out.mkdir()
    probe = (
        "import socket, subprocess\n"
        "res = []\n"
        "for name, fn in [('spawn', lambda: subprocess.run(['/bin/echo', 'x'])), ('net', lambda: socket.create_connection(('1.1.1.1', 80), timeout=2)),"
        f" ('write', lambda: open({str(tmp_path / 'stray.txt')!r}, 'w').write('x')), ('ok', lambda: open({str(out / 'ok.txt')!r}, 'w').write('x'))]:\n"
        "    try:\n        fn(); res.append(name + ':allowed')\n"
        "    except Exception:\n        res.append(name + ':blocked')\n"
        "print(' '.join(res))\n"
    )
    pkg = str(Path(__file__).resolve().parents[1] / "backend")
    r = subprocess.run(["/usr/bin/sandbox-exec", "-p", _sandbox_profile(out, pkg), sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=60)
    assert r.stdout.split() == ["spawn:blocked", "net:blocked", "write:blocked", "ok:allowed"], (r.stdout, r.stderr)
