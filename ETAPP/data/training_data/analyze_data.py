import json, re

with open("ETAPP/data/training_data/training_data_qwen_format_fc.json", "r") as f:
    data = json.load(f)

users = set()
queries = set()
pairs = set()

for item in data:
    inp = item["input"]
    nm = re.search(r"'Name': '([^']+)'", inp)
    # get the LAST user message (the actual query for this turn)
    qm = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", inp, re.DOTALL)
    # the first user message is the original query
    name = nm.group(1) if nm else "?"
    query = qm[0].strip() if qm else "?"
    users.add(name)
    queries.add(query)
    pairs.add((name, query))

print(f"Total samples: {len(data)}")
print(f"Unique users: {len(users)}")
print(f"Unique queries (instructions): {len(queries)}")
print(f"Unique (user, query) pairs: {len(pairs)}")
print(f"Avg turns per pair: {len(data)/max(len(pairs),1):.1f}")
print(f"\nUsers: {sorted(users)}")
