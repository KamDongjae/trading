"""Validate and evaluate small Python entry rules without importing model code."""

import ast
import json
import operator
from pathlib import Path


RULE_PATH = "strategies/binance_v3_short_entry.py"
DEFAULT_RULE = "True"
BINANCE_V3_SHORT_PUP_MAX = 0.50
BINANCE_V3_SHORT_TAKE_PROFIT_PCT = 48.0
BINANCE_V3_ROUND_TRIP_COST_PRICE_PCT = 1.4
SHORT_TUNING_PATH = "strategies/binance_v3_short_tuning.json"
SHORT_PUP_CANDIDATES = (0.45, 0.47, 0.50)
SHORT_TAKE_PROFIT_CANDIDATES = (0.0, 41.0, 48.0, 49.0)
FEATURES = ("rsi", "atr_pct", "r24", "r168", "mkt_r4", "mkt_r24", "p_up", "exp4", "age_d")
COMPARISONS = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
    ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}
COMBINATIONS = {ast.BitAnd: operator.and_, ast.BitOr: operator.or_}


LOSS_ADD_ROI_PCT = -60.0


def short_tuning(root):
    try:
        data = json.loads((Path(root) / SHORT_TUNING_PATH).read_text(encoding="utf-8"))
        probability, target = data["p_up_max"], data["take_profit_pct"]
        if (type(probability) in (int, float) and probability in SHORT_PUP_CANDIDATES
                and type(target) in (int, float) and target in SHORT_TAKE_PROFIT_CANDIDATES):
            return probability, target
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return BINANCE_V3_SHORT_PUP_MAX, BINANCE_V3_SHORT_TAKE_PROFIT_PCT


def _ast(expression):
    if not isinstance(expression, str) or len(expression) > 350:
        raise ValueError("Entry rule must be a Python expression of at most 350 characters")
    try:
        node = ast.parse(expression.strip(), mode="eval").body
    except SyntaxError as error:
        raise ValueError("Invalid entry rule syntax") from error
    if sum(1 for _ in ast.walk(node)) > 60:
        raise ValueError("Entry rule has too many conditions")
    _evaluate(node, dict.fromkeys(FEATURES, 1.0))
    return node


def _operand(node, features):
    if isinstance(node, ast.Name) and node.id in features:
        return features[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (int, float) and -1e9 <= node.value <= 1e9:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return -_operand(node.operand, features)
    raise ValueError("Entry rules can compare current-bar features and numeric literals")


def _evaluate(node, features):
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return node.value
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARISONS:
        return COMPARISONS[type(node.ops[0])](
            _operand(node.left, features), _operand(node.comparators[0], features)
        )
    if isinstance(node, ast.BinOp) and type(node.op) in COMBINATIONS:
        return COMBINATIONS[type(node.op)](_evaluate(node.left, features), _evaluate(node.right, features))
    raise ValueError("Entry rules support comparisons combined with '&' and '|'")


def normalize_rule(expression):
    return ast.unparse(_ast(expression))


def rule_source(expression):
    expression = normalize_rule(expression)
    return (
        '"""Auto-published entry rule for the Binance V3 short simulation."""\n\n\n'
        f"def entry_filter({', '.join(FEATURES)}):\n"
        f"    return {expression}\n"
    )


def read_rule(path, expected):
    source = path.read_text(encoding="utf-8")
    if source != rule_source(expected):
        raise ValueError("Entry-rule source differs from the published strategy")
    return normalize_rule(ast.unparse(ast.parse(source).body[1].body[0].value))


def evaluate_rule(expression, frame):
    node = _ast(expression)
    names = {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}
    return _evaluate(node, {name: frame[name] for name in names})
