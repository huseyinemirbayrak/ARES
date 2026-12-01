"""Static stagnation checks only. No candidate execution occurs in this module."""
import ast
import json
import re


def normalize_analysis(raw):
    """Normalize a diagnostic summary, not arbitrary JSON or an empty placeholder."""
    def meaningful(value):
        return (isinstance(value, str) and len(value.strip().split()) >= 3 and
            bool(re.search(r"\b(input|expected|actual|return|branch|condition|loop|bound(?:ary)?|index|observed|instead|fail(?:s|ed|ure)?|path|output|value|error)\b", value, re.I)) and
            value.strip().lower() not in {"no analysis available", "nothing to report", "i do not know"})
    if isinstance(raw, str):
        return raw.strip() if meaningful(raw) else None
    if not isinstance(raw, dict) or not raw or not all(isinstance(k, str) for k in raw):
        return None
    # Accept the actual pilot shape (input/expected/actual/error), or a substantive
    # path explanation. Unknown-only keys are not analysis. Zero/False are values.
    has_observation = (any(k in raw and raw[k] is not None for k in ("input", "call"))
        and "expected" in raw and "actual" in raw
        and meaningful(raw.get("error", raw.get("explanation"))))
    has_path = any(meaningful(raw.get(k)) for k in ("analysis", "explanation", "code_path", "branch", "reasoning"))
    if not (has_observation or has_path):
        return None
    # Keep legitimate structured input/output values; reject non-JSON/nonfinite data.
    try:
        return "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False, allow_nan=False)}" for key, value in raw.items())
    except (TypeError, ValueError):
        return None


def compact_trace(trace):
    """Lossless event rendering: locals are deltas, never discarded for prompt space."""
    if trace is None:
        return "[not available in blind mode]"
    lines = ["BEGIN_TRACE", "L=line R=return B=branch. Locals retain prior values; -removed lists deleted names.",
             json.dumps({k: v for k, v in trace.items() if k != "events"}, separators=(",", ":"))]
    previous = {}
    for event in trace.get("events", []):
        if event.get("event") in ("line", "return") and "locals" in event:
            local = event["locals"]
            delta = {k: v for k, v in local.items() if k not in previous or
                     json.dumps(v, sort_keys=True) != json.dumps(previous[k], sort_keys=True)}
            entry = {"@"+k: v for k, v in event.items() if k not in ("event", "line", "locals")}
            entry.update(delta)
            removed = sorted(set(previous)-set(local))
            if removed:
                entry["-removed"] = removed
            lines.append(f"{'L' if event['event']=='line' else 'R'}{event['line']} " + json.dumps(entry, separators=(",", ":")))
            previous = local
        elif event.get("event") == "branch":
            rest = {k:v for k,v in event.items() if k not in ('event','line','taken')}
            lines.append(f"B{event['line']} " + json.dumps(event.get('taken')) +
                         (" " + json.dumps(rest, separators=(",", ":")) if rest else ""))
        else:
            lines.append(json.dumps(event, separators=(",", ":")))
    return "\n".join(lines + ["END_TRACE"])


def fit_prompt(system, required, memories, num_ctx, output_tokens=768):
    """Byte-BPE upper bound plus 256 chat-template tokens; keep all required evidence.

    Intended for the configured Qwen byte-BPE model. This is deliberately stricter
    than chars/4 estimates. If required evidence does not fit, do not call the LLM.
    """
    def bound(text):
        return len(system.encode("utf-8")) + len(text.encode("utf-8")) + 256
    if bound(required) + output_tokens > num_ctx:
        raise ValueError("repair_prompt_exceeds_context: required code, feedback and full trace cannot fit")
    user = required
    included = 0
    for lesson in memories:
        addition = "\nDefender-only lesson:\n" + lesson
        if bound(user + addition) + output_tokens <= num_ctx:
            user += addition
            included += 1
    return user, {"num_ctx": num_ctx, "input_token_upper_bound": bound(user),
        "reserved_output_tokens": output_tokens, "chat_template_allowance": 256,
        "memory_lessons_included": included, "memory_lessons_omitted": len(memories)-included,
        "trace_complete_in_prompt": True, "budget_method": "utf8-byte-bpe-upper-bound-v1"}


def stagnation_reason(code, previous_codes):
    tree = ast.parse(code)
    for old in previous_codes:
        try:
            if ast.dump(tree) == ast.dump(ast.parse(old)):
                return "unchanged_patch"
        except SyntaxError:
            continue
    # A narrow syntactic warning, not a general equivalence proof. Do not simplify
    # or rewrite the model patch. Calls/attributes/walrus expressions are excluded.
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp):
            seen = set()
            for value in node.values:
                if any(isinstance(n, (ast.Call, ast.Attribute, ast.NamedExpr)) for n in ast.walk(value)):
                    continue
                key = ast.dump(value)
                if key in seen:
                    return "syntactically_redundant_boolean_term"
                seen.add(key)
    return None


def same_observations(left, right):
    """Same visible-test observations is stagnation evidence, not global equivalence."""
    def signature(suite):
        return [(t.test_id, t.passed, t.actual_output, t.error_message) for t in suite.test_details]
    return bool(left.test_details) and signature(left) == signature(right)
