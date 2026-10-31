import pathlib

p = pathlib.Path("reelforge/package.py")
s = p.read_text(encoding="utf-8")
BS = chr(92)
nl = chr(10)  # real newline

broken_join = '"' + nl + '"' + ".join("
fixed_join = '"' + BS + "n" + '".join('
broken_tail = ')' + nl + chr(10) + '        + "' + nl + '",'
fixed_tail = '        )' + nl + '        + "' + BS + 'n",'

before = s
s = s.replace(broken_join, fixed_join)
s = s.replace(broken_tail, fixed_tail)
if s == before:
    raise SystemExit("nothing replaced — inspect the file manually")
p.write_text(s, encoding="utf-8")

import ast

ast.parse(p.read_text(encoding="utf-8"))
print("fixed and parses")
