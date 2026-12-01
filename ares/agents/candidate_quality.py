"""Conservative static screening/ranking, never a replacement for Docker tests."""
import ast
import difflib


def assess(clean, mutated):
    before, after = ast.parse(clean), ast.parse(mutated)
    original_updates={ast.dump(n) for n in ast.walk(before) if isinstance(n,ast.AugAssign)}
    for node in ast.walk(after):
        if isinstance(node, ast.AugAssign):
            if ast.dump(node) in original_updates:
                continue
            if isinstance(node.op, (ast.BitAnd, ast.BitOr)) and isinstance(node.value, ast.Name) and isinstance(node.target, ast.Name) and node.target.id == node.value.id:
                return False, "identity_bitwise_update_non_progress", 100
            if isinstance(node.value, ast.Constant) and node.value.value == 0 and isinstance(node.op,(ast.Add,ast.Sub)):
                return False, "neutral_zero_update", 100
            if isinstance(node.value, ast.BinOp) and isinstance(node.value.op,(ast.Add,ast.Sub)) and isinstance(node.value.right,ast.Constant) and node.value.right.value==0:
                if isinstance(node.target,ast.Name) and isinstance(node.value.left,ast.Name) and node.target.id==node.value.left.id:
                    return False, "identity_update_via_zero_offset", 100
    # Reject changes to strict indexed-loop guards that admit the exhausted boundary.
    for old,new in zip([n for n in ast.walk(before) if isinstance(n,ast.While)],
                       [n for n in ast.walk(after) if isinstance(n,ast.While)]):
        if isinstance(old.test,ast.Compare) and isinstance(new.test,ast.Compare) and len(old.test.ops)==len(new.test.ops)==1:
            if isinstance(old.test.ops[0],ast.Lt) and isinstance(new.test.ops[0],ast.LtE) and any(isinstance(n,ast.Subscript) for n in ast.walk(new)):
                return False,"indexed_loop_exhausted_boundary_risk",100
        controls={n.id for n in ast.walk(old.test) if isinstance(n,ast.Name)}
        old_assigns=[n for n in ast.walk(old) if isinstance(n,ast.Assign)]
        new_assigns=[n for n in ast.walk(new) if isinstance(n,ast.Assign)]
        for a,b in zip(old_assigns,new_assigns):
            if len(a.targets)==1 and isinstance(a.targets[0],ast.Name) and a.targets[0].id in controls:
                if isinstance(a.value,ast.BinOp) and isinstance(a.value.op,ast.Add) and isinstance(a.value.right,ast.Constant) and a.value.right.value==1:
                    reduced=b.value.left if isinstance(b.value,ast.BinOp) and isinstance(b.value.op,ast.Add) and isinstance(b.value.right,ast.Constant) and b.value.right.value==0 else b.value
                    if ast.dump(reduced)==ast.dump(a.value.left):
                        return False,"loop_update_dropped_progress_offset",100
    a,b=ast.unparse(before).splitlines(),ast.unparse(after).splitlines()
    changed="\n".join(
        line for tag,i,k,j,l in difflib.SequenceMatcher(a=a,b=b).get_opcodes() if tag!='equal' for line in b[j:l])
    # Data-dependent condition changes first; global initialization/accumulation last.
    if changed.lstrip().startswith(("if ","elif ")):
        return True,"conditional_boundary_preferred",0
    if any(token in changed for token in ("+=","-=","*=","&=","|=")):
        return True,"broad_accumulator_or_loop_update",80
    if " = " in changed:
        return True,"initialization_or_index_change",50
    return True,"local_expression_change",20
