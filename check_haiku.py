import json

def model_ids(path, label):
    ids = set()
    for line in open(path):
        r = json.loads(line)
        if r.get("model") == "claude":
            ids.add(r.get("model_id"))
    print(label + ":")
    for i in ids:
        print("   " + str(i))
    return ids

print("=== model_id do Haiku nas duas coletas ===")
print()
maio = model_ids("results/runs_20260512_200501.jsonl", "MAIO")
print()
junho = model_ids("results/runs_20260620_034710.jsonl", "JUNHO")
print()
if maio == junho:
    print(">>> IDENTICAS - mesma string nas duas coletas")
else:
    print(">>> DIFERENTES - a string mudou entre as coletas")
    print("    So em maio:", maio - junho)
    print("    So em junho:", junho - maio)
