# ARM Pipeline Simulator

A Python-based simulator for a 5-stage ARM instruction pipeline, built for CMSC 412 (Computer Architecture) at UMBC.

## What it does

Takes an instruction file and a data file as input and simulates the execution of ARM instructions through a classic 5-stage pipeline:

- **IF** — Instruction Fetch
- **ID** — Instruction Decode
- **EX** — Execute
- **MEM** — Memory Access
- **WB** — Write Back

Outputs the clock cycle at which each instruction completes each pipeline stage, including handling of hazards, branch instructions, and cache miss stalls.

## Supported Instructions
LDUR, STUR, LDURD, STURD, MOVZ, MOVK,
ADD, ADDI, MUL, SUB, SUBI, AND, ANDI, ORR, ORRI, LSL, LSR,
FADD, FSUB, FMUL, CBZ, CBNZ, B, HLT

## Usage

```bash
python3 simulator.py <instruction_file> <data_file> <output_file>
```

**Example:**
```bash
python3 simulator.py inst.txt data.txt output.txt
```

## Example Output

Each instruction is displayed with the cycle it completed each pipeline stage:
ADD X1, X2, X3    IF=1  ID=2  EX=3  MEM=4  WB=5
LDUR X4, [X5]     IF=2  ID=3  EX=4  MEM=5  WB=6
...
## Files

| File | Description |
|---|---|
| `simulator.py` | Final simulator implementation |
| `inst` / `inst2` | Example instruction input files |
| `data` / `data2` | Example data input files |

## Technical Details

- Written in Python 3
- Implements instruction-level pipeline simulation with cycle-accurate tracking
- Handles I-cache miss stalls via `if_ready` cycle resolution
- Branch targets resolved via label mapping
- Each instruction tracked as an object with per-stage cycle fields

## Course

CMSC 411 — Computer Architecture, University of Maryland Baltimore County (UMBC)