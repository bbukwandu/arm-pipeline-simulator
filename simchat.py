#!/usr/bin/env python3
import sys

VALID_INSTRUCTS = {
    "LDUR","STUR","LDURD","STURD","MOVZ","MOVK",
    "ADD","ADDI","MUL","SUB","SUBI","AND","ANDI","ORR","ORRI","LSL","LSR",
    "FADD","FSUB","FMUL",
    "CBZ","CBNZ","B","HLT"
}

# ---------------------------------------------------------------------------
# Instruction
# ---------------------------------------------------------------------------

class Instruction:
    def __init__(self, instructTxt, opcode, operands, lineNum, label=None):
        self.instructTxt = instructTxt
        self.opcode      = opcode.upper()
        self.operands    = operands      # already validated/converted ints+strings
        self.lineNum     = lineNum
        self.label       = label

        # pipeline stage completion cycles (None = not yet reached)
        self.IF  = None
        self.ID  = None
        self.EX  = None
        self.MEM = None
        self.WB  = None

        # IF-stall support
        self.if_ready = None   # clock cycle when cache miss resolves
        self.if_addr  = None   # byte address that missed

        # EX tracking
        self.ex_start = None   # clock cycle instruction entered EX (IU1 or FP1)

        # misc
        self.flushed = False

        # register dependency info — set after operands are validated
        self.dest_reg = None   # int register number, or None
        self.src_regs = []     # list of int register numbers
        self._set_registers()

    def _set_registers(self):
        op  = self.opcode
        ops = self.operands

        if op == "LDUR":
            self.dest_reg = ops[0]   # integer dest
            self.src_regs = [ops[1]] # integer base reg

        elif op == "LDURD":
            self.dest_reg = ops[0]   # FP dest (offset 32+)
            self.src_regs = [ops[1]] # integer base reg

        elif op == "STUR":
            self.dest_reg = None
            self.src_regs = [ops[0], ops[1]]

        elif op == "STURD":
            self.dest_reg = None
            self.src_regs = [ops[1]] # only integer base reg matters

        elif op in ("MOVZ", "MOVK"):
            self.dest_reg = ops[0]
            self.src_regs = []

        elif op in ("ADD","SUB","MUL","AND","ORR"):
            self.dest_reg = ops[0]
            self.src_regs = [ops[1], ops[2]]

        elif op in ("FADD","FSUB","FMUL"):
            self.dest_reg = ops[0]   # FP dest (offset 32+)
            self.src_regs = [ops[1], ops[2]]  # FP sources (offset 32+)

        elif op in ("ADDI","SUBI","ANDI","ORRI","LSL","LSR"):
            # ops = [rd, rs, imm_str]
            self.dest_reg = ops[0]
            self.src_regs = [ops[1]]

        elif op in ("CBZ","CBNZ"):
            # ops = [rs, label_str]
            self.dest_reg = None
            self.src_regs = [ops[0]]

        elif op in ("B","HLT"):
            self.dest_reg = None
            self.src_regs = []

# ---------------------------------------------------------------------------
# Memory / Cache / Bus
# ---------------------------------------------------------------------------

class Memory:
    """256-word flat array. Instructions at word 0+, data at word 64+."""
    def __init__(self, instructions, data):
        self.words = [0] * 256
        for i in range(len(instructions)):
            self.words[i] = i
        for i, val in enumerate(data):
            self.words[64 + i] = val

    def get_block(self, byte_addr):
        """Return the 4-word block that contains byte_addr."""
        word_idx    = byte_addr // 4
        block_start = (word_idx // 4) * 4
        return self.words[block_start : block_start + 4]


class ICache:
    """Direct-mapped, 4 blocks, block size = 4 words."""
    def __init__(self):
        self.blocks   = [None] * 4
        self.requests = 0
        self.hits     = 0

    def access(self, byte_addr):
        self.requests += 1
        word_idx  = byte_addr // 4
        block_idx = word_idx // 4
        slot      = block_idx % 4
        tag       = block_idx // 4
        if self.blocks[slot] and self.blocks[slot]["tag"] == tag:
            self.hits += 1
            return True
        return False

    def load_block(self, byte_addr, memory):
        word_idx  = byte_addr // 4
        block_idx = word_idx // 4
        slot      = block_idx % 4
        tag       = block_idx // 4
        self.blocks[slot] = {"tag": tag, "words": memory.get_block(byte_addr)}


class DCache:
    """2-way set-associative, 2 sets, block size = 4 words, LRU replacement, write-back."""
    def __init__(self):
        self.sets     = [[], []]   # each set holds up to 2 blocks
        self.requests = 0
        self.hits     = 0

    def _addr_to_set_tag(self, byte_addr):
        word_idx  = byte_addr // 4
        block_num = word_idx // 4
        set_index = block_num % 2
        tag       = block_num // 2
        return set_index, tag

    def access(self, byte_addr, clock, is_store):
        self.requests += 1
        set_index, tag = self._addr_to_set_tag(byte_addr)
        for block in self.sets[set_index]:
            if block["tag"] == tag:
                self.hits += 1
                block["last_used"] = clock
                if is_store:
                    block["dirty"] = True
                return True
        return False

    def load_block(self, byte_addr, clock, memory, is_store):
        set_index, tag = self._addr_to_set_tag(byte_addr)
        cache_set = self.sets[set_index]
        if len(cache_set) == 2:
            victim = min(cache_set, key=lambda b: b["last_used"])
            cache_set.remove(victim)
        cache_set.append({"tag": tag, "dirty": is_store, "last_used": clock})


class MemoryBus:
    """Shared bus between I-Cache and D-Cache. 3 cycles per word, serialised."""
    def __init__(self):
        self.busy_until = 0

    def request(self, clock, num_words=4):
        start           = max(clock, self.busy_until)
        self.busy_until = start + num_words * 3
        return self.busy_until   # cycle when data is ready

# ---------------------------------------------------------------------------
# Instruction helpers
# ---------------------------------------------------------------------------

def get_unit(opcode):
    """Return 'IU', 'FP', or None (no EX stage)."""
    if opcode in ("HLT","B","CBZ","CBNZ"):
        return None
    if opcode in ("FADD","FSUB","FMUL"):
        return "FP"
    return "IU"

def get_result_cycle(opcode):
    """
    Cycle offset from ex_start at which the result is FIRST AVAILABLE
    for forwarding (0-based, so 0 = IU1/FP1, 1 = IU2/FP2, …).

    Spec forwarding table:
      IU1 (sub=0): AND/ANDI/ORR/ORRI/LSL/LSR/LDUR/STUR/LDURD/STURD/MOVZ/MOVK  → 1-cycle result
      IU2 (sub=1): ADD/ADDI/SUB/SUBI                                            → 2-cycle result
      IU3 (sub=2): MUL                                                           → 3-cycle result
      FP3 (sub=2): FADD/FSUB                                                    → 3-cycle result
      FP6 (sub=5): FMUL                                                          → 6-cycle result
    """
    if opcode in ("ADD","ADDI","SUB","SUBI"):
        return 1          # ready after IU2 (offset 1)
    elif opcode == "MUL":
        return 2          # ready after IU3 (offset 2)
    elif opcode in ("FADD","FSUB"):
        return 2          # ready after FP3 (offset 2)
    elif opcode == "FMUL":
        return 5          # ready after FP6 (offset 5)
    else:
        return 0          # ready after IU1/FP1 (offset 0) — loads, stores, shifts, etc.

def get_ex_total_slots(opcode):
    """
    Total pipeline slots the instruction occupies in EX.
    IU always occupies 3 slots (IU1→IU2→IU3) regardless of when result is ready.
    FP occupies 3 for FADD/FSUB, 6 for FMUL.
    """
    unit = get_unit(opcode)
    if unit == "IU":
        return 3
    elif opcode in ("FADD","FSUB"):
        return 3
    elif opcode == "FMUL":
        return 6
    return 0

def compute_mem_address(inst, regs):
    base_reg = inst.operands[1]
    offset   = int(inst.operands[2])
    return regs[base_reg] + offset

# ---------------------------------------------------------------------------
# Forwarding / hazard detection
# ---------------------------------------------------------------------------

def result_available_at(producer):
    """
    Return the earliest clock cycle at which producer's result can be forwarded.
    For loads (LDUR/LDURD): data is available after MEM, not after EX.
    For everything else: available at ex_start + result_cycle.
    Returns None if the result is not yet available.
    """
    if producer.opcode in ("LDUR", "LDURD"):
        # Loaded value available after MEM completes
        return producer.MEM  # None if MEM not done yet
    if producer.ex_start is None:
        return None
    return producer.ex_start + get_result_cycle(producer.opcode)

def has_data_hazard(inst, in_pipeline, clock):
    """
    Return True if inst must stall in ID this cycle.
    Only the nearest (most-recent) unretired writer of each source register matters.
    Forwarding: once a producer has entered EX (ex_start set this or previous cycle),
    or has finished EX, the consumer can proceed in ID.
    FP instructions check FP source data hazards at EX entry, not at ID.
    """
    for src in inst.src_regs:
        # FP register sources in FP instructions are checked at EX entry, not at ID.
        if src >= 32 and inst.opcode in ("FADD","FSUB","FMUL","LDURD","STURD"):
            continue
        # Find nearest (most recent IF) producer that hasn't retired (WB not done)
        nearest = None
        for prod in in_pipeline:
            if prod is inst:
                continue
            if prod.IF is None or prod.IF >= inst.IF:
                continue
            if prod.dest_reg != src:
                continue
            if prod.WB is not None:
                continue   # already retired
            if nearest is None or prod.IF > nearest.IF:
                nearest = prod

        if nearest is None:
            continue   # no hazard for this source

        # Branches need the actual computed value, so forwarding is strict:
        # result must be available from a PREVIOUS cycle (avail < clock) or
        # producer already past EX (EX < clock).
        # Non-branches: any EX sub-stage same-cycle OK (ex_start <= clock).
        is_branch = inst.opcode in ("CBZ", "CBNZ")
        avail = result_available_at(nearest)

        is_load = nearest.opcode in ("LDUR", "LDURD")

        if is_branch:
            # Branch needs actual value from prev cycle
            if not is_load and avail is not None and avail < clock:
                continue
            if nearest.EX is not None and nearest.EX < clock:
                # For loads: MEM must also be done (data comes from memory)
                if is_load:
                    if nearest.MEM is not None and nearest.MEM < clock:
                        continue
                else:
                    continue
        else:
            if is_load:
                # Load data available only after MEM stage (MEM forwarding)
                if nearest.EX is not None:
                    continue  # in or past MEM — forwarded
            else:
                # Non-load: any EX sub-stage same-cycle OK
                if nearest.ex_start is not None and nearest.ex_start <= clock:
                    continue
                if nearest.EX is not None:
                    continue

        # Not ready — must stall
        return True

    return False

# ---------------------------------------------------------------------------
# Register file update (WB)
# ---------------------------------------------------------------------------

def update_regs(inst, regs, memory):
    op  = inst.opcode
    ops = inst.operands

    if op == "MOVZ":
        regs[ops[0]] = int(ops[1]) << int(ops[2])
    elif op == "MOVK":
        imm   = int(ops[1])
        shift = int(ops[2])
        mask  = ~(0xFFFF << shift)
        regs[ops[0]] = (regs[ops[0]] & mask) | (imm << shift)
    elif op == "ADD":
        regs[ops[0]] = regs[ops[1]] + regs[ops[2]]
    elif op == "ADDI":
        regs[ops[0]] = regs[ops[1]] + int(ops[2])
    elif op == "SUB":
        regs[ops[0]] = regs[ops[1]] - regs[ops[2]]
    elif op == "SUBI":
        regs[ops[0]] = regs[ops[1]] - int(ops[2])
    elif op == "MUL":
        regs[ops[0]] = regs[ops[1]] * regs[ops[2]]
    elif op == "AND":
        regs[ops[0]] = regs[ops[1]] & regs[ops[2]]
    elif op == "ANDI":
        regs[ops[0]] = regs[ops[1]] & int(ops[2])
    elif op == "ORR":
        regs[ops[0]] = regs[ops[1]] | regs[ops[2]]
    elif op == "ORRI":
        regs[ops[0]] = regs[ops[1]] | int(ops[2])
    elif op == "LSL":
        regs[ops[0]] = regs[ops[1]] << int(ops[2])
    elif op == "LSR":
        regs[ops[0]] = regs[ops[1]] >> int(ops[2])
    elif op == "LDUR":
        addr     = regs[ops[1]] + int(ops[2])
        word_idx = (addr - 0x100) // 4
        regs[ops[0]] = memory.words[64 + word_idx]
    # LDURD, STURD, STUR, FP ops, branches, HLT — no integer writeback needed

# ---------------------------------------------------------------------------
# Branch helpers
# ---------------------------------------------------------------------------

def flush_fetched(in_pipeline):
    """
    Flush the instruction that completed IF but hasn't started ID yet
    (i.e. the speculative fetch behind a branch).
    """
    for inst in in_pipeline:
        if inst.IF is not None and inst.ID is None:
            inst.flushed = True
            in_pipeline.remove(inst)
            return

def handle_branch(inst, in_pipeline, instructions, labels, fetch_idx, regs, memory):
    """Resolve branch in ID stage. Return updated fetch_idx."""
    # Forward any not-yet-WB'd source values so branch reads the correct register value
    for src in inst.src_regs:
        for prod in in_pipeline:
            if prod is inst or prod.IF is None or prod.IF >= inst.IF:
                continue
            if prod.dest_reg != src:
                continue
            if prod.WB is None and prod.EX is not None:
                # Producer finished EX but not WB yet — apply forwarding now
                update_regs(prod, regs, memory)
            elif prod.WB is None and prod.ex_start is not None:
                # Producer still in EX — compute result now (forwarded value)
                update_regs(prod, regs, memory)
    op = inst.opcode
    if op == "B":
        flush_fetched(in_pipeline)
        return labels[inst.operands[0].upper()]

    elif op == "CBZ":
        if regs[inst.operands[0]] == 0:
            flush_fetched(in_pipeline)
            return labels[inst.operands[1].upper()]
        return fetch_idx   # not taken

    elif op == "CBNZ":
        if regs[inst.operands[0]] != 0:
            flush_fetched(in_pipeline)
            return labels[inst.operands[1].upper()]
        return fetch_idx   # not taken

    return fetch_idx


def ex_data_ready(inst, in_pipeline, clock):
    """
    Return True if all source register values are available for EX entry.
    For FP instructions, FP sources are checked here (deferred from ID).
    For loads (LDUR/LDURD), data comes from MEM stage.
    """
    for src in inst.src_regs:
        nearest = None
        for prod in in_pipeline:
            if prod is inst:
                continue
            if prod.IF is None or prod.IF >= inst.IF:
                continue
            if prod.dest_reg != src:
                continue
            if prod.WB is not None:
                continue
            if nearest is None or prod.IF > nearest.IF:
                nearest = prod
        if nearest is None:
            continue
        is_load = nearest.opcode in ("LDUR", "LDURD")
        if is_load:
            # Load data available after MEM completes
            if nearest.MEM is not None and nearest.MEM < clock:
                continue
        else:
            avail = result_available_at(nearest)
            if avail is not None and avail < clock:
                continue
            if nearest.EX is not None and nearest.EX < clock:
                continue
        # Not ready yet
        return False
    return True

# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------

def simulate(instructions, labels, memory, icache, dcache, bus):
    regs        = [0] * 32
    clock       = 0
    fetch_idx   = 0
    in_pipeline = []   # instructions currently active in the pipeline
    executed    = []   # ordered list of all instances (including loop iterations)

    def fresh_copy(src):
        c = Instruction(src.instructTxt, src.opcode, list(src.operands),
                        src.lineNum, src.label)
        return c

    mem_free_from = 0   # earliest cycle MEM stage is free to accept a new instruction
    # Track earliest cycle each IU sub-stage is free (IU1=slot0, IU2=slot1, IU3=slot2)
    # An instruction entering IU1 at cycle C occupies slot0@C, slot1@C+1, slot2@C+2
    # (unless stalled at slot2 waiting for MEM — but for entry-blocking purposes
    #  we only need to know when each slot is free to accept the next instruction)
    iu_slot_free = [0, 0, 0]   # iu_slot_free[i] = earliest clock slot i is free
    fp_slot_free = [0] * 6     # same for FP (6 sub-stages)

    while True:
        clock += 1

        # ------------------------------------------------------------------ WB
        # An instruction whose MEM cycle completed in a *previous* cycle writes back.
        for inst in list(in_pipeline):
            if inst.MEM is not None and inst.WB is None and clock > inst.MEM:
                inst.WB = clock
                update_regs(inst, regs, memory)

        # ------------------------------------------------------------------ MEM
        # Only one instruction occupies MEM at a time.
        # mem_free_from tracks the earliest clock at which a new instruction
        # may enter MEM (= the cycle after the previous MEM instruction finishes).
        if clock >= mem_free_from:
            candidates = [
                i for i in in_pipeline
                if i.EX is not None and i.MEM is None
                and get_unit(i.opcode) is not None
            ]
            fp_cands = [i for i in candidates if get_unit(i.opcode) == "FP"]
            iu_cands = [i for i in candidates if get_unit(i.opcode) == "IU"]
            chosen = fp_cands if fp_cands else iu_cands
            if chosen:
                # If multiple instructions are ready for MEM, choose the oldest.
                # FP candidates were already separated above, so FP still has priority.
                mst = min(chosen, key=lambda x: x.IF if x.IF is not None else 10**9)
                if mst.opcode in ("LDUR","STUR","LDURD","STURD"):
                    is_store  = mst.opcode in ("STUR","STURD")
                    byte_addr = compute_mem_address(mst, regs)
                    words = 4   # all loads/stores use one 4-word cache block
                    hit = dcache.access(byte_addr, clock, is_store)
                    if hit:
                        mst.MEM = clock
                        mem_free_from = clock + 1
                    else:
                        ready = bus.request(clock, num_words=words)
                        dcache.load_block(byte_addr, ready, memory, is_store)
                        mst.MEM = ready
                        mem_free_from = ready + 1
                else:
                    mst.MEM = clock
                    mem_free_from = clock + 1

        # ------------------------------------------------------------------ EX
        # Each instruction advances through its EX sub-stages independently.
        # Structural rules:
        #   - Only one instruction may ENTER a unit (IU1 or FP1) per cycle.
        #   - Only one instruction may EXIT EX (per unit type) per cycle — when
        #     multiple instructions are stalled at the last sub-stage waiting for
        #     MEM, only the oldest (earliest IF) exits each cycle.

        # At most one IU instruction may exit EX per cycle (MEM stage is the
        # serialisation point; allowing two IU exits would let them both queue for
        # MEM in the same cycle, which the spec does not support).
        # FP instructions also limited to one exit per cycle for the same reason.
        iu_ex_done = False
        fp_ex_done = False

        for inst in in_pipeline:
            if inst.ID is None or inst.ID >= clock:
                continue
            if inst.EX is not None:
                continue
            unit = get_unit(inst.opcode)
            if unit is None:
                continue

            # Try to assign ex_start this cycle if the unit entry is free
            if inst.ex_start is None:
                if unit == "IU":
                    # Can only enter IU1 if all 3 slots are free at their
                    # respective cycles: slot0 free at clock, slot1 free at
                    # clock+1, slot2 free at clock+2.
                    can_enter = (
                        clock >= iu_slot_free[0] and
                        clock + 1 >= iu_slot_free[1] and
                        clock + 2 >= iu_slot_free[2]
                    )
                    if not can_enter:
                        continue
                    if not ex_data_ready(inst, in_pipeline, clock):
                        continue   # source values not yet ready for EX entry
                    # In-order issue: no older instruction (any unit) waiting to enter EX
                    older_waiting = any(
                        o is not inst and
                        o.ID is not None and o.ex_start is None and o.EX is None and
                        get_unit(o.opcode) is not None and o.IF < inst.IF
                        for o in in_pipeline
                    )
                    if older_waiting:
                        continue
                    inst.ex_start = clock
                    iu_slot_free[0] = clock + 1
                    iu_slot_free[1] = clock + 2
                    # IU3 is reserved for the normal third IU cycle.
                    # MEM waiting is handled later by the MEM scheduler.
                    iu_slot_free[2] = clock + 3
                else:  # FP
                    n = get_ex_total_slots(inst.opcode)
                    can_enter = all(clock + i >= fp_slot_free[i] for i in range(n))
                    if not can_enter:
                        continue
                    if not ex_data_ready(inst, in_pipeline, clock):
                        continue   # source values not yet ready for EX entry
                    # In-order issue for FP (same global check)
                    older_waiting_fp = any(
                        o is not inst and
                        o.ID is not None and o.ex_start is None and o.EX is None and
                        get_unit(o.opcode) is not None and o.IF < inst.IF
                        for o in in_pipeline
                    )
                    if older_waiting_fp:
                        continue
                    inst.ex_start = clock
                    for i in range(n - 1):
                        fp_slot_free[i] = clock + i + 1
                    # Last FP slot is reserved for the normal final FP cycle.
                    # MEM waiting is handled later by the MEM scheduler.
                    fp_slot_free[n - 1] = clock + n

            # How many cycles has this instruction been in EX?
            elapsed = clock - inst.ex_start   # 0 on first cycle
            total   = get_ex_total_slots(inst.opcode)

            if elapsed >= total - 1:
                # EX completes when the instruction reaches its final EX sub-stage.
                # If MEM is busy, the instruction waits with EX recorded and is
                # selected later by the MEM scheduler.
                if unit == "IU":
                    if iu_ex_done:
                        continue
                    inst.EX = clock
                    iu_ex_done = True
                else:  # FP
                    if fp_ex_done:
                        continue
                    inst.EX = clock
                    fp_ex_done = True

        # ------------------------------------------------------------------ ID
        # The oldest instruction that has completed IF and not yet completed ID
        # may advance to ID this cycle, subject to data hazards.
        # Structural hazard (functional unit busy) is NOT checked here — the
        # spec says branching instructions don't stall for structural hazards,
        # and regular instructions simply wait for the unit at EX entry.

        for inst in in_pipeline:
            if inst.IF is not None and inst.ID is None:
                # data hazard check
                if not has_data_hazard(inst, in_pipeline, clock):
                    # structural hazard check: can the instruction enter its EX unit
                    # next cycle? If not, it stays in ID (blocking IF).
                    unit = get_unit(inst.opcode)
                    struct_blocked = False
                    # In-order issue: ANY older instruction (any unit) that has
                    # decoded (ID done) but not yet entered EX blocks this one from exiting ID.
                    older_pending = any(
                        o is not inst and
                        o.ID is not None and o.ex_start is None and o.EX is None and
                        get_unit(o.opcode) is not None and o.IF < inst.IF
                        for o in in_pipeline
                    )
                    if unit == "IU":
                        struct_blocked = (clock + 1) < iu_slot_free[0] or older_pending
                    elif unit == "FP":
                        struct_blocked = (clock + 1) < fp_slot_free[0] or older_pending
                    if not struct_blocked:
                        inst.ID = clock
                        if inst.opcode in ("B","CBZ","CBNZ"):
                            fetch_idx = handle_branch(
                                inst, in_pipeline, instructions, labels, fetch_idx, regs, memory
                            )
                break   # only the oldest waiting instruction is considered

        # ------------------------------------------------------------------ IF
        # If an instruction is stalled waiting for a cache miss, service it first.
        stalled_in_if = False
        for inst in in_pipeline:
            if inst.IF is None:
                stalled_in_if = True
                if inst.if_ready is not None and clock >= inst.if_ready:
                    icache.load_block(inst.if_addr, memory)
                    inst.IF = clock
                break   # only one instruction can be in IF at a time

        # Fetch one instruction per cycle normally.
        # Termination handles stopping when first HLT reaches ID.
        id_blocked = any(i.IF is not None and i.IF < clock and i.ID is None for i in in_pipeline)
        if not stalled_in_if and not id_blocked and fetch_idx < len(instructions):
            proto     = instructions[fetch_idx]
            next_inst = fresh_copy(proto)
            byte_addr = fetch_idx * 4
            hit = icache.access(byte_addr)
            if hit:
                next_inst.IF = clock
            else:
                ready = bus.request(clock, num_words=4)
                next_inst.if_ready = ready
                next_inst.if_addr  = byte_addr
            in_pipeline.append(next_inst)
            executed.append(next_inst)
            fetch_idx += 1

        # ------------------------------------------------------------------ Termination
        # When first HLT completes ID, record second HLT's IF if pending, then return.
        for inst in in_pipeline:
            if inst.opcode == "HLT" and inst.ID is not None:
                # find second HLT in executed and resolve its IF if it had a miss
                for e in executed:
                    if e.opcode == "HLT" and e.IF is None and e.if_ready is not None:
                        e.IF = e.if_ready
                # fetch second HLT if not yet fetched at all
                hlts_fetched = sum(1 for i in executed if i.opcode == "HLT")
                if hlts_fetched < 2 and fetch_idx < len(instructions):
                    proto2    = instructions[fetch_idx]
                    next_inst = fresh_copy(proto2)
                    byte_addr = fetch_idx * 4
                    hit = icache.access(byte_addr)
                    if hit:
                        next_inst.IF = clock
                    else:
                        ready = bus.request(clock, num_words=4)
                        next_inst.IF = ready
                    in_pipeline.append(next_inst)
                    executed.append(next_inst)
                return executed

        # ------------------------------------------------------------------ Cleanup
        # Remove instructions that have completed the pipeline so the list
        # doesn't grow unboundedly.  Keep flushed instructions in the master
        # list so write_output can skip them; just don't leave them in
        # in_pipeline where they'd interfere with hazard checking.
        in_pipeline[:] = [
            i for i in in_pipeline
            if not (
                i.WB is not None or
                (i.opcode in ("B","CBZ","CBNZ") and i.ID is not None) or
                i.flushed
            )
        ]

        if clock > 2000:
            print("TIMEOUT — possible infinite loop in simulation")
            for inst in in_pipeline:
                print(f"  {inst.opcode:8s}  IF={inst.IF}  ID={inst.ID}  "
                      f"EX={inst.EX}  MEM={inst.MEM}  WB={inst.WB}")
            return executed

# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_instructions(filename):
    instructions = []
    labels       = {}

    with open(filename, "r") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.split(";")[0].strip()
            origin_line = line
            if not line:
                continue

            label = None
            if ":" in line:
                lpart, line = line.split(":", 1)
                label = lpart.strip().replace(" ", "")
                labels[label.upper()] = len(instructions)
                line = line.strip()
                if not line:
                    continue

            parts  = line.split(None, 1)   # split on any whitespace
            opcode = parts[0].upper()

            if opcode not in VALID_INSTRUCTS:
                print(f"Error on line {line_num}: Unknown instruction '{opcode}'")
                sys.exit(1)

            raw_ops = []
            if len(parts) > 1:
                raw_ops = split_operands(parts[1])

            operands = validate_operands(opcode, raw_ops, line_num)
            inst = Instruction(origin_line, opcode, operands, line_num, label)
            instructions.append(inst)

    return instructions, labels


def split_operands(text):
    """Split comma-separated operands, treating [Rx,#n] as one token."""
    text    = text.replace(" ", "")
    result  = []
    current = ""
    depth   = 0
    for ch in text:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            result.append(current)
            current = ""
        else:
            current += ch
    if current:
        result.append(current)
    return result


def validate_operands(opcode, ops, line_num):
    opcode = opcode.upper()

    if opcode in ("LDUR","STUR","LDURD","STURD"):
        if len(ops) != 2:
            raise ValueError(f"Line {line_num}: {opcode} requires Rd and [Rbase,#offset]")
        reg1       = parse_reg(ops[0], line_num)
        reg2, off  = parse_mem_operand(ops[1], line_num)
        return [reg1, reg2, off]

    elif opcode in ("MOVZ","MOVK"):
        if len(ops) < 2 or len(ops) > 3:
            raise ValueError(f"Line {line_num}: {opcode} used incorrectly")
        reg1  = parse_reg(ops[0], line_num)
        imm   = parse_imm(ops[1], line_num)
        shift = 0
        if len(ops) == 3:
            s = ops[2].upper()
            if not s.startswith("LSL"):
                raise ValueError(f"Line {line_num}: expected LSL shift suffix")
            shift = parse_imm(s[3:], line_num)
        return [reg1, str(imm), str(shift)]

    elif opcode == "HLT":
        if ops:
            raise ValueError(f"Line {line_num}: HLT takes no operands")
        return []

    elif opcode == "B":
        if len(ops) != 1:
            raise ValueError(f"Line {line_num}: B requires 1 label operand")
        return [ops[0].upper()]

    elif opcode in ("CBZ","CBNZ"):
        if len(ops) != 2:
            raise ValueError(f"Line {line_num}: {opcode} needs register and label")
        reg1 = parse_reg(ops[0], line_num)
        return [reg1, ops[1].upper()]

    elif opcode in ("ADD","SUB","MUL","AND","ORR","FADD","FSUB","FMUL"):
        if len(ops) != 3:
            raise ValueError(f"Line {line_num}: {opcode} requires Rd, Rs1, Rs2")
        return [parse_reg(ops[0], line_num),
                parse_reg(ops[1], line_num),
                parse_reg(ops[2], line_num)]

    elif opcode in ("ADDI","SUBI","ANDI","ORRI","LSL","LSR"):
        if len(ops) != 3:
            raise ValueError(f"Line {line_num}: {opcode} requires Rd, Rs, #imm")
        return [parse_reg(ops[0], line_num),
                parse_reg(ops[1], line_num),
                str(parse_imm(ops[2], line_num))]

    else:
        raise ValueError(f"Line {line_num}: Unknown instruction '{opcode}'")


def parse_reg(s, line_num=0):
    s = s.strip().upper()
    if s and s[0] in ("R","D") and s[1:].isdigit():
        num = int(s[1:])
        if num > 31:
            raise ValueError(f"Line {line_num}: register out of range: '{s}'")
        # D-registers live in slots 32-63 to avoid collision with R0-R31
        if s[0] == "D":
            return num + 32
        return num
    raise ValueError(f"Line {line_num}: invalid register '{s}'")


def parse_imm(s, line_num=0):
    s = s.strip()
    if s.startswith("#"):
        return int(s[1:])
    raise ValueError(f"Line {line_num}: expected immediate like #N, got '{s}'")


def parse_mem_operand(s, line_num=0):
    """Parse '[Rbase,#offset]' → (reg_num, offset_int)."""
    s = s.strip().lstrip("[").rstrip("]")
    parts = s.split(",", 1)
    if len(parts) != 2:
        raise ValueError(f"Line {line_num}: malformed memory operand '{s}'")
    reg = parse_reg(parts[0], line_num)
    off = parse_imm(parts[1], line_num)
    return reg, off


def parse_data(filename):
    data = []
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(int(line, 2))
    return data

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_output(output_file, executed, icache, dcache):
    with open(output_file, "w") as f:
        f.write(f"{'Cycle Number for Each Stage':<40} {'IF':>6} {'ID':>6} "
                f"{'EX3/FP6':>8} {'MEM':>6} {'WB':>6}\n")

        for inst in executed:
            if inst.flushed:
                continue

            label = f"{inst.label}: " if inst.label else ""
            name  = f"{label}{inst.instructTxt.strip()}"

            def fmt(v):
                return str(v) if v is not None else ""

            f.write(f"{name:<40} {fmt(inst.IF):>6} {fmt(inst.ID):>6} "
                    f"{fmt(inst.EX):>8} {fmt(inst.MEM):>6} {fmt(inst.WB):>6}\n")

        f.write(f"\nTotal number of access requests for instruction cache: "
                f"{icache.requests}\n")
        f.write(f"Number of instruction cache hits: {icache.hits}\n")
        f.write(f"\nTotal number of access requests for data cache: "
                f"{dcache.requests}\n")
        f.write(f"Number of data cache hits: {dcache.hits}\n")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) != 4:
        print("Usage: simulator inst.txt data.txt output.txt")
        sys.exit(1)

    inst_file   = sys.argv[1]
    data_file   = sys.argv[2]
    output_file = sys.argv[3]

    instructions, labels = parse_instructions(inst_file)
    data    = parse_data(data_file)
    memory  = Memory(instructions, data)
    icache  = ICache()
    dcache  = DCache()
    bus     = MemoryBus()

    executed = simulate(instructions, labels, memory, icache, dcache, bus)
    write_output(output_file, executed, icache, dcache)


if __name__ == "__main__":
    main()
