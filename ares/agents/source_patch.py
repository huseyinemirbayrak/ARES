"""Exact, single-span model edit application. No execution or patch synthesis."""
import ast
import json


def numbered_source(source):
    return "\n".join(f"{i:04d} | {line}" for i, line in enumerate(source.splitlines(), 1))


def apply_source_patch(source, patch):
    result = {"structured_patch_valid": False, "patch_applied": False,
              "reason": "invalid_patch_schema", "code": None}
    if not isinstance(patch, dict) or not all(k in patch for k in ("start_line", "end_line", "original", "replacement")):
        return result
    start, end = patch["start_line"], patch["end_line"]
    if type(start) is not int or type(end) is not int or not all(isinstance(patch[k], str) for k in ("original", "replacement")):
        return result
    lines = source.splitlines(keepends=True)
    if not 1 <= start <= end <= len(lines):
        result["reason"] = "nonexistent_source_span"
        return result
    last = lines[end-1].rstrip("\r\n")
    original = "".join(lines[start-1:end-1]) + last
    if patch["original"] != original:
        result["reason"] = "original_text_mismatch"
        # Echo only the span the model selected in the already-visible artifact.
        # The strict anchor excludes its final newline; record it separately so
        # the exact source span (including CRLF) remains reconstructable.
        result["expected_original"] = original
        result["source_span_final_newline"] = lines[end-1][len(last):]
        return result
    result["structured_patch_valid"] = True
    if patch["replacement"] == original:
        result["reason"] = "unchanged_patch"
        return result
    # Preserve every byte outside the selected span, including its final newline.
    code = "".join(lines[:start-1]) + patch["replacement"] + lines[end-1][len(last):] + "".join(lines[end:])
    result.update(patch_applied=True, code=code, reason=None)
    return result


def relevance_reason(original, patched, function_name):
    """Reject edits confined to other code or introducing unrelated top-level code."""
    old, new = ast.parse(original), ast.parse(patched)
    def target(tree):
        return next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function_name), None)
    before, after = target(old), target(new)
    if before is None or after is None:
        return "invalid_syntax_or_missing_function"
    if ast.dump(before) == ast.dump(after):
        return "irrelevant_patch" if ast.dump(old) != ast.dump(new) else "unchanged_patch"
    # Only the specified function may change; do not silently remove other edits.
    old.body[old.body.index(before)] = ast.Pass()
    new.body[new.body.index(after)] = ast.Pass()
    return "outside_target_function" if ast.dump(old) != ast.dump(new) else None


def readable_trace(trace):
    """Readable observations with lossless local deltas; never editable Python."""
    if trace is None:
        return "READ-ONLY DIAGNOSTIC EVIDENCE: unavailable in blind mode."
    lines = ["BEGIN READ-ONLY OBSERVATIONS — NEVER PATCH TEXT",
             "Line numbers refer to editable source. Visits are before execution; locals persist until changed.",
             json.dumps({k:v for k,v in trace.items() if k != "events"}, separators=(",", ":"))]
    previous = {}
    for event in trace.get("events", []):
        line, kind = event.get("line"), event.get("event")
        if kind in ("line", "return"):
            local = event.get("locals", {})
            delta = {k:v for k,v in local.items() if k not in previous or json.dumps(v,sort_keys=True)!=json.dumps(previous[k],sort_keys=True)}
            removed = sorted(set(previous)-set(local))
            detail = ", ".join(f"{k}: {json.dumps(v,separators=(',',':'))}" for k,v in delta.items())
            if removed:
                detail += "; removed locals: " + ", ".join(removed)
            lines.append(f"Line {line} {'return' if kind=='return' else 'visit'}" + (f": {detail}" if detail else "") + ".")
            previous = local
        elif kind == "branch":
            lines.append(f"Line {line} condition {'true' if event.get('taken') else 'false'}.")
        else:
            lines.append("Observation: " + json.dumps(event,separators=(",", ":")))
    return "\n".join(lines + ["END READ-ONLY OBSERVATIONS"])
