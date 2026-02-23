# analyze_contacts.py
import json
from collections import defaultdict
import sys

def compute_uptime(file):
    with open(file) as f:
        ticks = json.load(f)
    counters = defaultdict(int)
    total = len(ticks)
    for t in ticks:
        for c in t.get("contacts", []):
            if c.get("up"):
                pair = tuple(sorted([c["a"], c["b"]]))
                counters[pair] += 1
    # produce uptime fractions
    uptimes = {pair: counters[pair] / total for pair in counters}
    # print sorted
    for pair, frac in sorted(uptimes.items(), key=lambda x: -x[1]):
        print(pair, f"{frac*100:.1f}% up")
    if not uptimes:
        print("No contacts found in file.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_contacts.py contacts_file.json")
    else:
        compute_uptime(sys.argv[1])