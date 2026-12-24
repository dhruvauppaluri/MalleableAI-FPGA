"""Four-outstanding striped reader safety check using incremental ABC BMC."""
import argparse
from pathlib import Path
import re
import subprocess

RTL = Path("rtl/memory/hbm_striped_reader.sv")
FRAMES = 14


def export(directory, mode):
    # Mirror the SAT target's -set-at 1 reset 1 without constraining later resets.
    marker = "`ifdef FORMAL\n"
    text = RTL.read_text()
    if text.count(marker) != 1:
        raise ValueError("expected a single formal section")
    (directory / "reader.sv").write_text(text.replace(
        marker, marker + "    always @* if ($initstate) assume(reset);\n"))
    aig = f"reader-{mode}.aig"
    script = f"""
        read_verilog -formal -D SYNTHESIS -sv reader.sv;
        chparam -set ADDR_BITS 16 -set LANES 2 -set DATA_BYTES 4 -set STRIPE_BYTES 8
          -set MAX_BURST 2 -set OUTSTANDING 4 -set LOCAL_ADDRESSING {mode}
          -set ORDER_DEPTH 8 -set LANE_FIFO 8 hbm_striped_reader;
        prep -top hbm_striped_reader; delete -output o:*; memory_map; opt;
        async2sync; chformal -lower; techmap; opt; dffunmap; setundef -anyseq;
        aigmap; write_aiger -zinit {aig}
    """
    subprocess.run(["yosys", "-q", "-p", " ".join(script.split())], cwd=directory, check=True)
    with (directory / aig).open("rb") as source:
        fields = source.readline().split()
    # No ordinary outputs, 22 bad-state properties and 5 constraints.
    if fields[4] != b"0" or fields[6:8] != [b"22", b"5"]:
        raise ValueError(f"unexpected property counts {fields}")
    return aig


def verify(log):
    # ABC may exit zero on a counterexample or timeout. Require every frame.
    frames = re.findall(r"^\s*(\d+) \+ : Var =", log, re.M)
    if frames != list(map(str, range(FRAMES))) or f"No output asserted in {FRAMES} frames." not in log:
        raise ValueError("incomplete or failing proof")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    for mode in (1, 0):
        aig = export(args.directory, mode)
        path = args.directory / f"abc-{mode}.log"
        command = f"read_aiger {aig}; print_stats; fold; strash; print_stats; bmc3 -F {FRAMES} -v"
        with path.open("w") as out:
            subprocess.run(["yosys-abc", "-c", command], cwd=args.directory,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        verify(path.read_text())
        print(f"PASS {FRAMES} frames LOCAL_ADDRESSING={mode}", flush=True)


if __name__ == "__main__":
    main()
