"""inject_loras の検証テスト。

handler.py は import 時に CUDA チェックと runpod.serverless.start を実行するため、
AST で inject_loras 関数と定数だけを抽出して実行する（本体コードは実行しない）。
"""
import ast
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

src = open(os.path.join(HERE, "handler.py"), encoding="utf-8").read()
tree = ast.parse(src)

wanted_funcs = {"inject_loras"}
wanted_assigns = {"_NODE_SAMPLING", "_LORA_NODE_ID_START", "_MAX_LORAS"}
nodes = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
        nodes.append(node)
    elif isinstance(node, ast.Assign):
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        if names & wanted_assigns:
            nodes.append(node)

assert nodes, "抽出対象が見つからない"
mod = ast.Module(body=nodes, type_ignores=[])
ns = {"copy": copy}
exec(compile(mod, "handler_extract", "exec"), ns)
inject_loras = ns["inject_loras"]

WORKFLOWS = [
    "qwen_image_edit_1_1image.json",
    "qwen_image_edit_1_2image.json",
    "qwen_image_edit_1_3image.json",
]
SPECS = [("lora_a.safetensors", 0.8), ("lora_b.safetensors", 1.0)]

for wf_name in WORKFLOWS:
    wf = json.load(open(os.path.join(HERE, "workflow", wf_name), encoding="utf-8"))
    original = copy.deepcopy(wf)

    # 2件注入
    out = inject_loras(wf, SPECS)
    assert wf == original, f"{wf_name}: 入力 dict が変更されている（純関数でない）"
    assert out["66"]["inputs"]["model"] == ["901", 0], f"{wf_name}: 66 の接続先"
    assert out["901"]["inputs"]["model"] == ["900", 0], f"{wf_name}: 901 の接続元"
    assert out["900"]["inputs"]["model"] == ["89", 0], f"{wf_name}: 900 の接続元"
    assert out["89"]["inputs"]["model"] == ["37", 0], f"{wf_name}: 89 は不変のはず"
    assert out["900"]["class_type"] == "LoraLoaderModelOnly"
    assert out["901"]["class_type"] == "LoraLoaderModelOnly"
    assert out["900"]["inputs"]["lora_name"] == "lora_a.safetensors"
    assert out["900"]["inputs"]["strength_model"] == 0.8
    assert out["901"]["inputs"]["lora_name"] == "lora_b.safetensors"
    assert out["901"]["inputs"]["strength_model"] == 1.0
    # 既存ノードが増減していないこと（+2 のみ）
    assert len(out) == len(original) + 2, f"{wf_name}: ノード数"

    # 空リストは完全無変更
    out_empty = inject_loras(wf, [])
    assert out_empty == original, f"{wf_name}: 空リストで変更されている"
    assert "900" not in out_empty

    # 1件注入
    out1 = inject_loras(wf, [("only.safetensors", 0.5)])
    assert out1["66"]["inputs"]["model"] == ["900", 0]
    assert out1["900"]["inputs"]["model"] == ["89", 0]

    print(f"OK: {wf_name}")

print("ALL TESTS PASSED")
