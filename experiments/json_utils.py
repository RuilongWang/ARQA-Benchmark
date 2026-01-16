import json
from typing import Any, Tuple


def parse_json_with_repair(text: str) -> Tuple[Any, bool]:
    """Parse JSON with a single lightweight repair attempt.

    Returns (obj, repaired) where repaired indicates whether a repair was applied.
    """
    try:
        return json.loads(text), False
    except Exception:
        pass
    repaired = text.strip()
    # Trim to outermost braces or brackets if extra prose leaked
    lbr = repaired.find("[")
    lbr2 = repaired.find("{")
    if lbr == -1 and lbr2 == -1:
        return None, True
    if lbr != -1 and (lbr2 == -1 or lbr < lbr2):
        rbr = repaired.rfind("]")
        if rbr != -1 and rbr > lbr:
            snippet = repaired[lbr : rbr + 1]
            try:
                return json.loads(snippet), True
            except Exception:
                return None, True
    else:
        rbr = repaired.rfind("}")
        if rbr != -1 and rbr > lbr2:
            snippet = repaired[lbr2 : rbr + 1]
            try:
                return json.loads(snippet), True
            except Exception:
                return None, True
    return None, True


