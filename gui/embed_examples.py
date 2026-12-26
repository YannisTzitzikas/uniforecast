"""Copies the example configurations of model/configs into gui/index.html.  Run after changing them: python gui/embed_examples.py"""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parent.parent; C = R / "model" / "configs"; H = R / "gui" / "index.html"
EX = (("greece", "Greece"), ("china", "China"), ("template", "Italy, with the scenario values of Greece"))
def examples(): return [dict(label=l, config=json.loads((C / f"{n}.json").read_text(encoding="utf8")), csv=(C / f"{n}_cohort.csv").read_text(encoding="utf8")) for n, l in EX]
if __name__ == "__main__":
    s = H.read_text(encoding="utf8"); t = "const EXAMPLES = /*EXAMPLES*/" + json.dumps(examples(), ensure_ascii=False).replace("</", "<\\/") + ";"
    s, n = re.subn(r"const EXAMPLES = /\*EXAMPLES\*/.*;", lambda m: t, s); assert n == 1; H.write_text(s, encoding="utf8", newline="\n"); print("examples written")
