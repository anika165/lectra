import re

FORMULA = " formulamark "
MATH_SIGN = re.compile(r"[=+×÷±√∑∫≤≥≠≈∞∂πθλμσΔΩωαβγφψρ^_<>|∈∪∩→∝−⋅·]")
NUMBER = re.compile(r"^[(\[]?[-$€£]?\d[\d.,:]*[%°)\].,;]*$")
MIXED = re.compile(r"^(?=.*\d)(?=.*[a-zA-Z])[\w.()/-]{1,8}$")
SINGLE = re.compile(r"^[(\[]?[b-hj-zB-HJ-Z][)\].,;]?$")


def mark_formulas(text):
    output, run = [], []

    def flush():
        signs = any(MATH_SIGN.search(token) for token in run)
        if signs and len(run) >= 3:
            output.append(FORMULA)
        else:
            output.extend("numbermark" if NUMBER.match(token) else token for token in run)
        run.clear()

    for token in text.split():
        if MATH_SIGN.search(token) or NUMBER.match(token) or MIXED.match(token) or SINGLE.match(token):
            run.append(token)
        else:
            flush()
            output.append(token)
    flush()
    return " ".join(output).lower()
