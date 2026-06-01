import sys

VALID_INSTRUCTS = {
    "LDUR", "STUR", "LDURD", "STURD", "MOVZ", "MOVK",
    "ADD", "ADDI", "MUL", "SUB", "SUBI", "AND", "ANDI", "ORR", "ORRI", "LSL", "LSR",
    "FADD", "FSUB", "FMUL",
    "CBZ", "CBNZ", "B", "HLT"
}


# Represents a single instruction instance moving through the pipeline.
# Created by parse_instructions() and copied by fresh_copy() inside simulate()
# for each loop iteration so every pass through the program gets fresh stage fields.
class Instruction:
    def __init__(self, instructTxt, opcode, operands, lineNum, label=None):
        self.instructTxt = instructTxt   # original line text, used for output display
        self.opcode      = opcode.upper()
        self.operands    = operands      # list of validated ints and strings
        self.lineNum     = lineNum       # file line number, used for error messages
        self.label       = label         # label string if this is a branch target, else None

        # Each field holds the clock cycle the instruction LEFT that stage (None = not reached)
        self.IF  = None
        self.ID  = None
        self.EX  = None
        self.MEM = None
        self.WB  = None

        self.if_ready = None   # cycle when an I-cache miss resolves
        self.if_addr  = None   # byte address of the missed I-cache access
        self.ex_start = None   # cycle this instruction first entered EX (IU1 or FP1)
        self.flushed  = False  # True if this instruction was squashed by a taken branch

        self.dest_reg = None   # register number this instruction writes to, or None
        self.src_regs = []     # list of register numbers this instruction reads from
        self._set_registers()

    # Sets dest_reg and src_regs based on the opcode and operands.
    # R registers are stored as integers 0-31, D (FP) registers as 32-63.
    # Not called externally — runs automatically at the end of __init__.
    def _set_registers(self):
        op  = self.opcode
        ops = self.operands

        if op == "LDUR":
            self.dest_reg = ops[0]
            self.src_regs = [ops[1]]
        elif op == "LDURD":
            self.dest_reg = ops[0]
            self.src_regs = [ops[1]]
        elif op == "STUR":
            self.dest_reg = None
            self.src_regs = [ops[0], ops[1]]
        elif op == "STURD":
            self.dest_reg = None
            self.src_regs = [ops[1]]
        elif op in ("MOVZ", "MOVK"):
            self.dest_reg = ops[0]
            self.src_regs = []
        elif op in ("ADD", "SUB", "MUL", "AND", "ORR"):
            self.dest_reg = ops[0]
            self.src_regs = [ops[1], ops[2]]
        elif op in ("FADD", "FSUB", "FMUL"):
            self.dest_reg = ops[0]
            self.src_regs = [ops[1], ops[2]]
        elif op in ("ADDI", "SUBI", "ANDI", "ORRI", "LSL", "LSR"):
            self.dest_reg = ops[0]
            self.src_regs = [ops[1]]
        elif op in ("CBZ", "CBNZ"):
            self.dest_reg = None
            self.src_regs = [ops[0]]
        elif op in ("B", "HLT"):
            self.dest_reg = None
            self.src_regs = []


# Flat 256-word array representing main memory.
# Instructions are loaded starting at word 0 (byte 0x000).
# Data words are loaded starting at word 64 (byte 0x100).
# Created in main() from the parsed instructions and data lists.
class Memory:
    def __init__(self, instructions, data):
        self.words = [0] * 256
        for i in range(len(instructions)):
            self.words[i] = i
        for i, val in enumerate(data):
            self.words[64 + i] = val

    # Returns the 4-word cache block containing the given byte address.
    # Called by ICache.load_block() and DCache.load_block() on a cache miss.
    # byte_addr (int): byte address of the access
    def get_block(self, byte_addr):
        word_idx    = byte_addr // 4
        block_start = (word_idx // 4) * 4
        return self.words[block_start : block_start + 4]


# Direct-mapped instruction cache with 4 blocks of 4 words each.
# Accessed every cycle during the IF stage of simulate().
# Created in main().
class ICache:
    def __init__(self):
        self.blocks   = [None] * 4
        self.requests = 0
        self.hits     = 0

    # Checks whether the instruction at byte_addr is cached.
    # Increments request and hit counters. Returns True on hit, False on miss.
    # Called from the IF section of simulate() each time an instruction is fetched.
    # byte_addr (int): byte address of the instruction to fetch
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

    # Loads the 4-word block containing byte_addr from memory into the cache.
    # Called from the IF section of simulate() once a cache miss penalty is served.
    # byte_addr (int): byte address that missed
    # memory (Memory): the main memory object to fetch the block from
    def load_block(self, byte_addr, memory):
        word_idx  = byte_addr // 4
        block_idx = word_idx // 4
        slot      = block_idx % 4
        tag       = block_idx // 4
        self.blocks[slot] = {"tag": tag, "words": memory.get_block(byte_addr)}


# 2-way set-associative data cache with 2 sets, 4-word blocks, LRU replacement, write-back.
# Accessed during the MEM stage of simulate() for LDUR, STUR, LDURD, STURD.
# Created in main().
class DCache:
    def __init__(self):
        self.sets     = [[], []]
        self.requests = 0
        self.hits     = 0

    # Converts a byte address to (set_index, tag) for cache lookup.
    # Called internally by access() and load_block().
    # byte_addr (int): byte address of the data access
    def _addr_to_set_tag(self, byte_addr):
        word_idx  = byte_addr // 4
        block_num = word_idx // 4
        set_index = block_num % 2
        tag       = block_num // 2
        return set_index, tag

    # Checks whether the data at byte_addr is cached.
    # Updates LRU timestamp and dirty bit on a hit. Returns True on hit, False on miss.
    # Called from the MEM section of simulate() for every load/store instruction.
    # byte_addr (int): effective data address computed from base register + offset
    # clock (int): current simulation cycle, used to update LRU timestamps
    # is_store (bool): True if this is a store instruction (sets dirty bit on hit)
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

    # Loads the block containing byte_addr into the D-cache, evicting LRU if full.
    # Called from the MEM section of simulate() after a cache miss is served by the bus.
    # byte_addr (int): effective data address that missed
    # clock (int): cycle the block was loaded, used as the initial LRU timestamp
    # memory (Memory): main memory to fetch the block from
    # is_store (bool): True if this is a store, marks new block as dirty immediately
    def load_block(self, byte_addr, clock, memory, is_store):
        set_index, tag = self._addr_to_set_tag(byte_addr)
        cache_set = self.sets[set_index]
        if len(cache_set) == 2:
            victim = min(cache_set, key=lambda b: b["last_used"])
            cache_set.remove(victim)
        cache_set.append({"tag": tag, "dirty": is_store, "last_used": clock})


# Shared memory bus used by both I-Cache and D-Cache.
# Serializes all memory requests — only one cache may use the bus at a time.
# Access time is 3 cycles per 32-bit word, so a 4-word block takes 12 cycles.
# Created in main().
class MemoryBus:
    def __init__(self):
        self.busy_until = 0

    # Queues a memory request and returns the cycle when the data will be ready.
    # If the bus is currently busy, the request waits until it is free.
    # Called from the IF and MEM sections of simulate() on every cache miss.
    # clock (int): the current simulation cycle when the miss was detected
    # num_words (int): number of 32-bit words to transfer (default 4 for a full block)
    def request(self, clock, num_words=4):
        start           = max(clock, self.busy_until)
        self.busy_until = start + num_words * 3
        return self.busy_until


# Returns which execution unit an instruction uses: 'IU', 'FP', or None.
# None means the instruction finishes in ID and never enters EX (branches, HLT).
# Called from the EX and ID sections of simulate(), and from ex_data_ready().
# opcode (str): the instruction mnemonic in uppercase
def get_unit(opcode):
    if opcode in ("HLT", "B", "CBZ", "CBNZ"):
        return None
    if opcode in ("FADD", "FSUB", "FMUL"):
        return "FP"
    return "IU"


# Returns the total number of EX sub-stages an instruction occupies.
# IU instructions always occupy 3 slots (IU1, IU2, IU3) regardless of result latency.
# FP instructions occupy 3 for FADD/FSUB and 6 for FMUL.
# Called from the EX section of simulate().
# opcode (str): the instruction mnemonic in uppercase
def get_ex_total_slots(opcode):
    unit = get_unit(opcode)
    if unit == "IU":
        return 3
    elif opcode in ("FADD", "FSUB"):
        return 3
    elif opcode == "FMUL":
        return 6
    return 0


# Returns the sub-stage offset (from ex_start) when the instruction's result is
# first available for forwarding. 0 = available after IU1/FP1, 1 = after IU2, etc.
# Called from result_available_at().
# opcode (str): the instruction mnemonic in uppercase
def get_result_cycle(opcode):
    if opcode in ("ADD", "ADDI", "SUB", "SUBI"):
        return 1
    elif opcode == "MUL":
        return 2
    elif opcode in ("FADD", "FSUB"):
        return 2
    elif opcode == "FMUL":
        return 5
    else:
        return 0


# Returns the earliest clock cycle at which a producer's result can be forwarded.
# For loads (LDUR/LDURD), the value comes from MEM rather than EX.
# Returns None if the result is not yet available.
# Called from has_data_hazard() and ex_data_ready().
# producer (Instruction): the instruction that writes the register being read
def result_available_at(producer):
    if producer.opcode in ("LDUR", "LDURD"):
        return producer.MEM
    if producer.ex_start is None:
        return None
    return producer.ex_start + get_result_cycle(producer.opcode)


# Returns True if the instruction must stall in ID due to a data hazard this cycle.
# Finds the most recent unretired writer of each source register and checks whether
# forwarding can cover it. FP source registers for FP instructions are not checked
# here — they are deferred to ex_data_ready() at EX entry.
# Called from the ID section of simulate().
# inst (Instruction): the instruction currently in the ID stage
# in_pipeline (list of Instruction): all instructions currently active in the pipeline
# clock (int): the current simulation cycle
def has_data_hazard(inst, in_pipeline, clock):
    for src in inst.src_regs:
        if src >= 32 and inst.opcode in ("FADD", "FSUB", "FMUL", "LDURD", "STURD"):
            continue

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

        is_branch = inst.opcode in ("CBZ", "CBNZ")
        is_load   = nearest.opcode in ("LDUR", "LDURD")
        avail     = result_available_at(nearest)

        if is_branch:
            if not is_load and avail is not None and avail < clock:
                continue
            if nearest.EX is not None and nearest.EX < clock:
                if is_load:
                    if nearest.MEM is not None and nearest.MEM < clock:
                        continue
                else:
                    continue
        else:
            if is_load:
                if nearest.EX is not None:
                    continue
            else:
                if nearest.ex_start is not None and nearest.ex_start <= clock:
                    continue
                if nearest.EX is not None:
                    continue

        return True

    return False


# Returns True if all source register values are ready for an instruction to enter EX.
# This is stricter than has_data_hazard() and requires results from previous cycles.
# Used for FP instructions whose data hazards are resolved at EX entry, not at ID.
# Called from the EX section of simulate() before allowing an instruction into IU1 or FP1.
# inst (Instruction): the instruction trying to enter EX
# in_pipeline (list of Instruction): all instructions currently active in the pipeline
# clock (int): the current simulation cycle
def ex_data_ready(inst, in_pipeline, clock):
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
            if nearest.MEM is not None and nearest.MEM < clock:
                continue
        else:
            avail = result_available_at(nearest)
            if avail is not None and avail < clock:
                continue
            if nearest.EX is not None and nearest.EX < clock:
                continue
        return False
    return True


# Computes the effective byte address for a load or store instruction.
# Uses the current register file to look up the base register value.
# Called from the MEM section of simulate() to determine the D-cache address.
# inst (Instruction): a load or store instruction (LDUR, STUR, LDURD, STURD)
# regs (list of int): the current integer register file (32 entries)
def compute_mem_address(inst, regs):
    base_reg = inst.operands[1]
    offset   = int(inst.operands[2])
    return regs[base_reg] + offset


# Updates the integer register file after an instruction completes WB.
# FP instructions, stores, branches, and HLT do not modify the integer registers.
# Called from the WB section of simulate() and from handle_branch() for forwarding.
# inst (Instruction): the instruction completing writeback
# regs (list of int): the integer register file to update (32 entries, modified in place)
# memory (Memory): needed for LDUR to read the loaded value from memory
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
        addr         = regs[ops[1]] + int(ops[2])
        word_idx     = (addr - 0x100) // 4
        regs[ops[0]] = memory.words[64 + word_idx]


# Removes the speculatively fetched instruction from the pipeline after a taken branch.
# The instruction sitting in IF that has not yet reached ID is marked flushed and removed.
# Called from handle_branch() whenever a branch turns out to be taken.
# in_pipeline (list of Instruction): the active pipeline list, modified in place
def flush_fetched(in_pipeline):
    for inst in in_pipeline:
        if inst.IF is not None and inst.ID is None:
            inst.flushed = True
            in_pipeline.remove(inst)
            return


# Resolves a branch instruction in the ID stage.
# First applies any needed forwarding so the register file has the correct value,
# then checks the branch condition and updates fetch_idx if the branch is taken.
# Returns the updated fetch_idx (int) pointing to the next instruction to fetch.
# Called from the ID section of simulate() when a B, CBZ, or CBNZ leaves ID.
# inst (Instruction): the branch instruction being resolved
# in_pipeline (list of Instruction): the active pipeline
# instructions (list of Instruction): the full parsed program instruction list
# labels (dict of str to int): maps label names to instruction list indices
# fetch_idx (int): current fetch position in the instruction list
# regs (list of int): the integer register file
# memory (Memory): needed by update_regs() to forward LDUR results
def handle_branch(inst, in_pipeline, instructions, labels, fetch_idx, regs, memory):
    for src in inst.src_regs:
        for prod in in_pipeline:
            if prod is inst or prod.IF is None or prod.IF >= inst.IF:
                continue
            if prod.dest_reg != src:
                continue
            if prod.WB is None and (prod.EX is not None or prod.ex_start is not None):
                update_regs(prod, regs, memory)

    op = inst.opcode
    if op == "B":
        flush_fetched(in_pipeline)
        return labels[inst.operands[0].upper()]
    elif op == "CBZ":
        if regs[inst.operands[0]] == 0:
            flush_fetched(in_pipeline)
            return labels[inst.operands[1].upper()]
        return fetch_idx
    elif op == "CBNZ":
        if regs[inst.operands[0]] != 0:
            flush_fetched(in_pipeline)
            return labels[inst.operands[1].upper()]
        return fetch_idx
    return fetch_idx


# Runs the main pipeline simulation loop until the first HLT reaches ID.
# Returns the list of all Instruction objects that entered the pipeline in program order,
# including all loop iterations, with stage cycle numbers filled in.
# Called from main().
# instructions (list of Instruction): the full parsed program
# labels (dict of str to int): maps label names to instruction list indices
# memory (Memory): the main memory object
# icache (ICache): the instruction cache
# dcache (DCache): the data cache
# bus (MemoryBus): the shared memory bus
def simulate(instructions, labels, memory, icache, dcache, bus):
    regs          = [0] * 32
    clock         = 0
    fetch_idx     = 0
    in_pipeline   = []
    executed      = []
    iu_slot_free  = [0, 0, 0]
    fp_slot_free  = [0] * 6
    mem_free_from = 0

    # Creates a fresh pipeline copy of a parsed instruction so each loop iteration
    # gets its own Instruction object with blank stage fields.
    # src (Instruction): the original parsed instruction template
    def fresh_copy(src):
        return Instruction(src.instructTxt, src.opcode, list(src.operands),
                           src.lineNum, src.label)

    while True:
        clock += 1

        # WB: any instruction whose MEM completed last cycle writes back now
        for inst in list(in_pipeline):
            if inst.MEM is not None and inst.WB is None and clock > inst.MEM:
                inst.WB = clock
                update_regs(inst, regs, memory)

        # MEM: admit one instruction to MEM per cycle; FP gets priority over IU
        if clock >= mem_free_from:
            candidates = [i for i in in_pipeline if i.EX is not None and i.MEM is None
                          and get_unit(i.opcode) is not None]
            fp_cands = [i for i in candidates if get_unit(i.opcode) == "FP"]
            iu_cands = [i for i in candidates if get_unit(i.opcode) == "IU"]
            chosen = fp_cands if fp_cands else iu_cands
            if chosen:
                mst = chosen[0]
                if mst.opcode in ("LDUR", "STUR", "LDURD", "STURD"):
                    is_store  = mst.opcode in ("STUR", "STURD")
                    byte_addr = compute_mem_address(mst, regs)
                    hit = dcache.access(byte_addr, clock, is_store)
                    if hit:
                        mst.MEM = clock
                        mem_free_from = clock + 1
                    else:
                        ready = bus.request(clock, num_words=4)
                        dcache.load_block(byte_addr, ready, memory, is_store)
                        mst.MEM          = ready
                        mem_free_from    = ready + 1
                        iu_slot_free[2]  = max(iu_slot_free[2],  mem_free_from + 1)
                        fp_slot_free[-1] = max(fp_slot_free[-1], mem_free_from + 1)
                else:
                    mst.MEM          = clock
                    mem_free_from    = clock + 1
                    iu_slot_free[2]  = max(iu_slot_free[2],  mem_free_from + 1)
                    fp_slot_free[-1] = max(fp_slot_free[-1], mem_free_from + 1)

        # EX: advance each instruction through its IU or FP sub-stages
        iu_ex_done = False
        fp_ex_done = False

        for inst in in_pipeline:
            if inst.ID is None or inst.ID >= clock or inst.EX is not None:
                continue
            unit = get_unit(inst.opcode)
            if unit is None:
                continue

            if inst.ex_start is None:
                older_waiting = any(
                    o is not inst and o.ID is not None and o.ex_start is None
                    and o.EX is None and get_unit(o.opcode) is not None and o.IF < inst.IF
                    for o in in_pipeline
                )
                if unit == "IU":
                    can_enter = (clock >= iu_slot_free[0] and
                                 clock + 1 >= iu_slot_free[1] and
                                 clock + 2 >= iu_slot_free[2])
                    if not can_enter or older_waiting or not ex_data_ready(inst, in_pipeline, clock):
                        continue
                    inst.ex_start   = clock
                    iu_slot_free[0] = clock + 1
                    iu_slot_free[1] = clock + 2
                    iu_slot_free[2] = max(clock + 3, mem_free_from + 1)
                else:
                    n = get_ex_total_slots(inst.opcode)
                    can_enter = all(clock + i >= fp_slot_free[i] for i in range(n))
                    if not can_enter or older_waiting or not ex_data_ready(inst, in_pipeline, clock):
                        continue
                    inst.ex_start = clock
                    for i in range(n - 1):
                        fp_slot_free[i] = clock + i + 1
                    fp_slot_free[n - 1] = max(clock + n, mem_free_from + 1)

            elapsed = clock - inst.ex_start
            total   = get_ex_total_slots(inst.opcode)

            if elapsed >= total - 1 and mem_free_from <= clock + 1:
                if unit == "IU" and not iu_ex_done:
                    inst.EX    = clock
                    iu_ex_done = True
                elif unit == "FP" and not fp_ex_done:
                    inst.EX    = clock
                    fp_ex_done = True

        # ID: the oldest instruction waiting in ID may leave this cycle if no hazards
        for inst in in_pipeline:
            if inst.IF is not None and inst.ID is None:
                if has_data_hazard(inst, in_pipeline, clock):
                    break
                unit = get_unit(inst.opcode)
                older_pending = any(
                    o is not inst and o.ID is not None and o.ex_start is None
                    and o.EX is None and get_unit(o.opcode) is not None and o.IF < inst.IF
                    for o in in_pipeline
                )
                struct_blocked = False
                if unit == "IU":
                    struct_blocked = (clock + 1) < iu_slot_free[0] or older_pending
                elif unit == "FP":
                    struct_blocked = (clock + 1) < fp_slot_free[0] or older_pending
                if not struct_blocked:
                    inst.ID = clock
                    if inst.opcode in ("B", "CBZ", "CBNZ"):
                        fetch_idx = handle_branch(
                            inst, in_pipeline, instructions, labels, fetch_idx, regs, memory
                        )
                break

        # IF: service a stalled instruction first, then fetch the next one
        stalled_in_if = False
        for inst in in_pipeline:
            if inst.IF is None:
                stalled_in_if = True
                if inst.if_ready is not None and clock >= inst.if_ready:
                    icache.load_block(inst.if_addr, memory)
                    inst.IF = clock
                break

        id_blocked = any(i.IF is not None and i.IF < clock and i.ID is None
                         for i in in_pipeline)
        if not stalled_in_if and not id_blocked and fetch_idx < len(instructions):
            next_inst = fresh_copy(instructions[fetch_idx])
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

        # Termination: stop when the first HLT completes ID.
        # Resolve any pending IF for the second HLT before returning.
        for inst in in_pipeline:
            if inst.opcode == "HLT" and inst.ID is not None:
                for e in executed:
                    if e.opcode == "HLT" and e.IF is None and e.if_ready is not None:
                        e.IF = e.if_ready
                hlts_fetched = sum(1 for i in executed if i.opcode == "HLT")
                if hlts_fetched < 2 and fetch_idx < len(instructions):
                    next_inst = fresh_copy(instructions[fetch_idx])
                    byte_addr = fetch_idx * 4
                    hit = icache.access(byte_addr)
                    if hit:
                        next_inst.IF = clock
                    else:
                        next_inst.IF = bus.request(clock, num_words=4)
                    in_pipeline.append(next_inst)
                    executed.append(next_inst)
                return executed

        # Cleanup: remove completed instructions to keep the pipeline list manageable
        in_pipeline[:] = [
            i for i in in_pipeline
            if not (i.WB is not None or
                    (i.opcode in ("B", "CBZ", "CBNZ") and i.ID is not None) or
                    i.flushed)
        ]

        if clock > 2000:
            print("TIMEOUT — simulation may be stuck in an infinite loop")
            for inst in in_pipeline:
                print(f"  {inst.opcode:8s}  IF={inst.IF}  ID={inst.ID}  "
                      f"EX={inst.EX}  MEM={inst.MEM}  WB={inst.WB}")
            return executed


# Reads the instruction file, strips comments, handles labels, validates operands,
# and returns a list of Instruction objects paired with a label-to-index map.
# Exits with an error message if any line is malformed or uses an unknown opcode.
# Called from main().
# filename (str): path to the assembly instruction file (inst.txt)
def parse_instructions(filename):
    instructions = []
    labels = {}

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

            parts  = line.split(None, 1)
            opcode = parts[0].upper()

            if opcode not in VALID_INSTRUCTS:
                print(f"Error on line {line_num}: Unknown instruction '{opcode}'")
                sys.exit(1)

            raw_ops  = split_operands(parts[1]) if len(parts) > 1 else []
            operands = validate_operands(opcode, raw_ops, line_num)
            instructions.append(Instruction(origin_line, opcode, operands, line_num, label))

    return instructions, labels


# Splits a comma-separated operand string into individual tokens,
# treating bracket expressions like [R1,#0] as a single token.
# Called from parse_instructions() for every non-HLT instruction line.
# text (str): the raw operand string after the opcode
def split_operands(text):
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


# Validates and converts raw operand tokens for a given opcode.
# Returns a list where registers are ints (R = 0-31, D = 32-63) and
# immediates are ints or strings depending on context.
# Raises ValueError with a descriptive message if anything is wrong.
# Called from parse_instructions() for every instruction.
# opcode (str): the instruction mnemonic in uppercase
# ops (list of str): raw operand tokens from split_operands()
# line_num (int): file line number, used in error messages
def validate_operands(opcode, ops, line_num):
    opcode = opcode.upper()

    if opcode in ("LDUR", "STUR", "LDURD", "STURD"):
        if len(ops) != 2:
            raise ValueError(f"Line {line_num}: {opcode} requires Rd and [Rbase,#offset]")
        reg1      = parse_reg(ops[0], line_num)
        reg2, off = parse_mem_operand(ops[1], line_num)
        return [reg1, reg2, off]

    elif opcode in ("MOVZ", "MOVK"):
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

    elif opcode in ("CBZ", "CBNZ"):
        if len(ops) != 2:
            raise ValueError(f"Line {line_num}: {opcode} needs register and label")
        return [parse_reg(ops[0], line_num), ops[1].upper()]

    elif opcode in ("ADD", "SUB", "MUL", "AND", "ORR", "FADD", "FSUB", "FMUL"):
        if len(ops) != 3:
            raise ValueError(f"Line {line_num}: {opcode} requires Rd, Rs1, Rs2")
        return [parse_reg(ops[0], line_num),
                parse_reg(ops[1], line_num),
                parse_reg(ops[2], line_num)]

    elif opcode in ("ADDI", "SUBI", "ANDI", "ORRI", "LSL", "LSR"):
        if len(ops) != 3:
            raise ValueError(f"Line {line_num}: {opcode} requires Rd, Rs, #imm")
        return [parse_reg(ops[0], line_num),
                parse_reg(ops[1], line_num),
                str(parse_imm(ops[2], line_num))]

    else:
        raise ValueError(f"Line {line_num}: Unknown instruction '{opcode}'")


# Parses and validates a register token such as R5 or D3.
# R registers return integers 0-31, D (FP) registers return 32-63.
# Raises ValueError if the token is not a valid register.
# Called from validate_operands() and parse_mem_operand().
# s (str): the raw register token
# line_num (int): file line number, used in error messages
def parse_reg(s, line_num=0):
    s = s.strip().upper()
    if s and s[0] in ("R", "D") and s[1:].isdigit():
        num = int(s[1:])
        if num > 31:
            raise ValueError(f"Line {line_num}: register out of range: '{s}'")
        return num + 32 if s[0] == "D" else num
    raise ValueError(f"Line {line_num}: invalid register '{s}'")


# Parses an immediate value token such as #5 or #-3 and returns the integer.
# Raises ValueError if the token does not start with #.
# Called from validate_operands() and parse_mem_operand().
# s (str): the raw immediate token
# line_num (int): file line number, used in error messages
def parse_imm(s, line_num=0):
    s = s.strip()
    if s.startswith("#"):
        return int(s[1:])
    raise ValueError(f"Line {line_num}: expected immediate like #N, got '{s}'")


# Parses a memory operand token such as [R1,#30] into (register_number, offset_int).
# Called from validate_operands() for LDUR, STUR, LDURD, STURD.
# s (str): the raw memory operand token including brackets
# line_num (int): file line number, used in error messages
def parse_mem_operand(s, line_num=0):
    s = s.strip().lstrip("[").rstrip("]")
    parts = s.split(",", 1)
    if len(parts) != 2:
        raise ValueError(f"Line {line_num}: malformed memory operand '{s}'")
    return parse_reg(parts[0], line_num), parse_imm(parts[1], line_num)


# Reads the data file and returns a list of 32-bit integers.
# Each non-empty line must be a 32-character binary string.
# Data is placed into memory starting at address 0x100 in main().
# Called from main().
# filename (str): path to the data file (data.txt)
def parse_data(filename):
    data = []
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(int(line, 2))
    return data


# Writes the simulation results to the output file in the required format.
# Outputs a stage cycle table for each instruction followed by cache statistics.
# Called from main().
# output_file (str): path to the output file to create or overwrite
# executed (list of Instruction): all instructions that entered the pipeline
# icache (ICache): instruction cache, used for request and hit counts
# dcache (DCache): data cache, used for request and hit counts
def write_output(output_file, executed, icache, dcache):
    def fmt(v):
        return str(v) if v is not None else ""

    with open(output_file, "w") as f:
        f.write(f"{'Cycle Number for Each Stage':<40} {'IF':>6} {'ID':>6} "
                f"{'EX3/FP6':>8} {'MEM':>6} {'WB':>6}\n")

        for inst in executed:
            if inst.flushed:
                continue
            label = f"{inst.label}: " if inst.label else ""
            name  = f"{label}{inst.instructTxt.strip()}"
            f.write(f"{name:<40} {fmt(inst.IF):>6} {fmt(inst.ID):>6} "
                    f"{fmt(inst.EX):>8} {fmt(inst.MEM):>6} {fmt(inst.WB):>6}\n")

        f.write(f"\nTotal number of access requests for instruction cache: {icache.requests}\n")
        f.write(f"Number of instruction cache hits: {icache.hits}\n")
        f.write(f"\nTotal number of access requests for data cache: {dcache.requests}\n")
        f.write(f"Number of data cache hits: {dcache.hits}\n")


# Entry point. Reads command-line arguments, builds all simulation objects,
# runs the simulation, and writes the output file.
def main():
    if len(sys.argv) != 4:
        print("Usage: simulator inst.txt data.txt output.txt")
        sys.exit(1)

    inst_file, data_file, output_file = sys.argv[1], sys.argv[2], sys.argv[3]

    instructions, labels = parse_instructions(inst_file)
    memory   = Memory(instructions, parse_data(data_file))
    icache   = ICache()
    dcache   = DCache()
    bus      = MemoryBus()

    executed = simulate(instructions, labels, memory, icache, dcache, bus)
    write_output(output_file, executed, icache, dcache)


if __name__ == "__main__":
    main()
