"""Bounded diagnostic traces through the existing Docker-only execution boundary."""
import ast
import json
import subprocess

from ares.referee.docker_executor import DockerExecutionError, run_python

MARKER = "__ARES_TRACE__"

# This string is interpreted ONLY by python inside the restricted container.
RUNNER = r'''
import ast, json, math, os, sys
p = json.loads(sys.stdin.read())
events = []
truncated = False
def value(v, depth=0):
    if type(v) in (bool, type(None)):
        return v
    if type(v) is int:
        return v if v.bit_length() < 128 else '<large int>'
    if type(v) is float:
        return v if math.isfinite(v) else '<nonfinite>'
    if type(v) is str:
        return v[:120]
    if depth < 2 and type(v) in (list, tuple):
        return [value(x, depth+1) for x in v[:8]]
    return '<omitted>'
def emit(event):
    global truncated
    if len(events) < 64:
        events.append(event)
    else:
        truncated = True
def trace(frame, event, arg):
    if frame.f_code.co_filename == '<ares-artifact>' and event in ('line', 'return'):
        local = {k: value(v) for k, v in sorted(frame.f_locals.items())[:8] if not k.startswith('__')}
        emit({'event': event, 'line': frame.f_lineno, 'locals': local})
    return trace
def branch(line, condition):
    decision = bool(condition)
    emit({'event': 'branch', 'line': line, 'taken': decision})
    return decision
class Instrument(ast.NodeTransformer):
    def visit_If(self, node):
        self.generic_visit(node)
        node.test = ast.copy_location(ast.Call(func=ast.Name(id='__ares_trace_branch', ctx=ast.Load()),
            args=[ast.Constant(node.lineno), node.test], keywords=[]), node.test)
        return node
    visit_While = visit_If
fd = os.dup(1)
null = os.open(os.devnull, os.O_WRONLY)
os.dup2(null, 1); os.dup2(null, 2); os.close(null)
env = {'math': math, '__ares_trace_branch': branch}
try:
    tree = ast.fix_missing_locations(Instrument().visit(ast.parse(p['code'])))
    exec(compile(tree, '<ares-artifact>', 'exec'), env, env)
    exec(compile(p['setup'], '<ares-setup>', 'exec'), env, env)
    sys.settrace(trace)
    actual = eval(compile(p['call'], '<ares-call>', 'eval'), env, env)
    sys.settrace(None)
    result = {'status': 'ok', 'actual': value(actual), 'events': events, 'truncated': truncated}
except Exception as exc:
    sys.settrace(None)
    result = {'status': 'runtime_error', 'error': type(exc).__name__, 'events': events, 'truncated': truncated}
if len(json.dumps(result)) > 6000:
    result['actual'] = '<omitted for trace budget>'
    result['truncated'] = True
    while events and len(json.dumps(result)) > 6000:
        events.pop()
os.write(fd, ('\n__ARES_TRACE__'+json.dumps(result)+'\n').encode())
'''


def trace_test(code, test, timeout_seconds, backend):
    from ares.referee.deterministic_referee import _check_code_safety
    violation = _check_code_safety(ast.parse(code))
    if violation:
        return {"status": "blocked", "reason": violation}
    try:
        proc = run_python(RUNNER, json.dumps({"code": code, "call": test.call_expr,
            "setup": test.setup_code or ""}), timeout_seconds, backend)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "events": []}
    if proc.returncode == 124:
        return {"status": "timeout", "events": []}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(MARKER):
            try:
                result = json.loads(line[len(MARKER):])
            except json.JSONDecodeError as exc:
                raise DockerExecutionError("Invalid diagnostic trace output") from exc
            result["test_id"] = test.test_id
            return result
    raise DockerExecutionError("Diagnostic Docker runner returned no trace")
