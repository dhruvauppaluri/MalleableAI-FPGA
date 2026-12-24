"""Slowest groups of paths of an early timing check: early_timing.py OUT.slack [GROUPS]"""
import collections
import re
import sys


def group(name):
    return re.sub(r'\d+', 'N', re.sub(r'_reg.*', '', name.replace('WRAPPER/CL/CORE/', '')))


def main():
    groups = collections.defaultdict(list)
    for line in open(sys.argv[1]):
        slack, levels, _, start, end = line.rstrip('\n').split('\t')
        groups[group(start), group(end)].append((float(slack), int(levels)))
    print(sum(map(len, groups.values())), 'paths with less than 1 ns to spare')
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    for (start, end), paths in sorted(groups.items(), key=lambda item: min(item[1]))[:limit]:
        print(f'{min(paths)[0]:.3f} ns  {max(p[1] for p in paths):2d} levels  {len(paths):5d} paths  {start} -> {end}')


if __name__ == '__main__':
    main()
