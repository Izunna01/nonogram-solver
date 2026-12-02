// Nonogram solver: exact line analysis by a small automaton, propagation to a
// fixed point, then backtracking search over line placements.
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
// Deterministic: every budget is a work counter, never the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------------------
// Line automaton
//
// For one line of length n with block lengths clue[0..k-1], walk the line left
// to right. A state is (j, r, sep): j blocks are finished, and either we are
// between blocks (r == 0; sep == 1 means the previous cell finished a block,
// so this cell must be the separator empty) or we are inside block j with r
// cells of it placed (1 <= r < clue[j]). Placing a block consumes its cells
// and the separator after it is forced by the sep state, so blocks can never
// sit adjacent. A full line is one path from the start state (0,0,0) to an
// accepting state (k,0,0) or (k,0,1).
// ---------------------------------------------------------------------------

interface LineMachine {
  n: number;
  clue: number[];
  k: number;
  stateCount: number;
  start: number;
  accept: Uint8Array; // accept[s] == 1
  // Flat transitions: nextEmpty[s] / nextFilled[s] is the state after an
  // empty / filled cell, or -1 when that value cannot follow state s.
  nextEmpty: Int32Array;
  nextFilled: Int32Array;
  // scratch, reused by every analysis of this line
  fwd: Uint8Array; // (n+1) * stateCount
  bwd: Uint8Array; // (n+1) * stateCount
  backCount: Int32Array; // (n+1) * stateCount, completions from (pos, state)
  forced: Int8Array; // scratch holding analyseLine's forced cells
}

function buildMachine(n: number, clue: number[]): LineMachine {
  const k = clue.length;
  const key = (j: number, r: number, sep: number) => j * 1000000 + r * 10 + sep;
  const ids = new Map<number, number>();
  const desc: [number, number, number][] = [];
  const add = (j: number, r: number, sep: number): number => {
    const kk = key(j, r, sep);
    let id = ids.get(kk);
    if (id === undefined) {
      id = desc.length;
      ids.set(kk, id);
      desc.push([j, r, sep]);
    }
    return id;
  };
  for (let j = 0; j <= k; j++) {
    add(j, 0, 0);
    add(j, 0, 1);
  }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r < clue[j]; r++) add(j, r, 0);
  }
  const S = desc.length;
  const nextEmpty = new Int32Array(S).fill(-1);
  const nextFilled = new Int32Array(S).fill(-1);
  const get = (j: number, r: number, sep: number) => ids.get(key(j, r, sep))!;
  for (let s = 0; s < S; s++) {
    const [j, r, sep] = desc[s];
    if (r === 0 && sep === 0) {
      // between blocks, free: stay empty, or start block j
      nextEmpty[s] = get(j, 0, 0);
      if (j < k) {
        if (clue[j] === 1) nextFilled[s] = get(j + 1, 0, 1);
        else nextFilled[s] = get(j, 1, 0);
      }
    } else if (r === 0 && sep === 1) {
      // separator cell right after a finished block: must be empty
      nextEmpty[s] = get(j, 0, 0);
    } else {
      // inside block j, r cells placed: only filled continues it
      if (r + 1 === clue[j]) nextFilled[s] = get(j + 1, 0, 1);
      else nextFilled[s] = get(j, r + 1, 0);
    }
  }
  const accept = new Uint8Array(S);
  accept[get(k, 0, 0)] = 1;
  accept[get(k, 0, 1)] = 1;
  return {
    n,
    clue,
    k,
    stateCount: S,
    start: get(0, 0, 0),
    accept,
    nextEmpty,
    nextFilled,
    fwd: new Uint8Array((n + 1) * S),
    bwd: new Uint8Array((n + 1) * S),
    backCount: new Int32Array((n + 1) * S),
    forced: new Int8Array(n),
  };
}

const COUNT_CAP = 64;

// Analyse one line against its known cells (Int8Array of UNKNOWN/EMPTY/FILLED).
// Returns the cells this line forces (in the machine's scratch `forced`
// array: UNKNOWN where it decides nothing), whether the line contradicts
// the known cells, and the number of placements consistent with them,
// capped at COUNT_CAP + 1. The scratch counts are left filled for
// enumeratePlacements to use.
function analyseLine(
  m: LineMachine,
  known: Int8Array,
): { forced: Int8Array; contradiction: boolean; placements: number } {
  const { n, stateCount: S, start, accept, nextEmpty, nextFilled } = m;
  const fwd = m.fwd;
  const bwd = m.bwd;
  const backCount = m.backCount;
  const forced = m.forced;
  fwd.fill(0);
  bwd.fill(0);
  backCount.fill(0);
  forced.fill(UNKNOWN);
  fwd[start] = 1;
  // forward reachability
  for (let p = 0; p < n; p++) {
    const kv = known[p];
    const base = p * S;
    const next = base + S;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (kv !== FILLED) {
        const ns = nextEmpty[s];
        if (ns >= 0) fwd[next + ns] = 1;
      }
      if (kv !== EMPTY) {
        const ns = nextFilled[s];
        if (ns >= 0) fwd[next + ns] = 1;
      }
    }
  }
  // backward reachability + completion counts
  const last = n * S;
  for (let s = 0; s < S; s++) {
    if (accept[s]) {
      bwd[last + s] = 1;
      backCount[last + s] = 1;
    }
  }
  for (let p = n - 1; p >= 0; p--) {
    const kv = known[p];
    const base = p * S;
    const next = base + S;
    for (let s = 0; s < S; s++) {
      let cnt = 0;
      let live = 0;
      if (kv !== FILLED) {
        const ns = nextEmpty[s];
        if (ns >= 0) {
          if (bwd[next + ns]) live = 1;
          cnt += backCount[next + ns];
        }
      }
      if (kv !== EMPTY) {
        const ns = nextFilled[s];
        if (ns >= 0) {
          if (bwd[next + ns]) live = 1;
          cnt += backCount[next + ns];
        }
      }
      if (cnt > COUNT_CAP) cnt = COUNT_CAP + 1;
      bwd[base + s] = live;
      backCount[base + s] = cnt;
    }
  }
  let contradiction = false;
  for (let p = 0; p < n; p++) {
    if (known[p] !== UNKNOWN) continue;
    const base = p * S;
    const next = base + S;
    let canFill = false;
    let canEmpty = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s] || !bwd[base + s]) continue;
      const ne = nextEmpty[s];
      if (ne >= 0 && bwd[next + ne]) canEmpty = true;
      const nf = nextFilled[s];
      if (nf >= 0 && bwd[next + nf]) canFill = true;
      if (canFill && canEmpty) break;
    }
    if (canFill && !canEmpty) forced[p] = FILLED;
    else if (canEmpty && !canFill) forced[p] = EMPTY;
    else if (!canFill && !canEmpty) contradiction = true;
  }
  // a line whose known cells admit no placement at all contradicts
  if (backCount[start] === 0) contradiction = true;
  const placements = Math.min(backCount[start], COUNT_CAP + 1);
  return { forced, contradiction, placements };
}

// Enumerate up to `cap` full placements of the line consistent with `known`.
// Only call when analyseLine says the count is small, and only right after
// that analyseLine call, since it reads the machine's scratch counts.
// Each placement is an Int8Array of EMPTY/FILLED of length n.
function enumeratePlacements(
  m: LineMachine,
  known: Int8Array,
  cap: number,
): Int8Array[] {
  const { n, nextEmpty, nextFilled } = m;
  const backCount = m.backCount;
  const S = m.stateCount;
  const out: Int8Array[] = [];
  const assign = new Int8Array(n);
  const walk = (p: number, s: number): void => {
    if (out.length >= cap) return;
    if (p === n) {
      if (m.accept[s]) out.push(assign.slice());
      return;
    }
    const kv = known[p];
    if (kv !== FILLED) {
      const ns = nextEmpty[s];
      if (ns >= 0 && backCount[(p + 1) * S + ns] > 0) {
        assign[p] = EMPTY;
        walk(p + 1, ns);
        if (out.length >= cap) return;
      }
    }
    if (kv !== EMPTY) {
      const ns = nextFilled[s];
      if (ns >= 0 && backCount[(p + 1) * S + ns] > 0) {
        assign[p] = FILLED;
        walk(p + 1, ns);
        if (out.length >= cap) return;
      }
    }
  };
  walk(0, m.start);
  return out;
}

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (s: string): number[] =>
    s === '0' ? [] : s.split(' ').map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

class Solver {
  w: number;
  h: number;
  rowMachines: LineMachine[];
  colMachines: LineMachine[];
  // cached placement count per line, refreshed whenever the line is analysed
  rowCounts: number[];
  colCounts: number[];
  grid: Int8Array;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    this.rowMachines = p.rows.map((c) => buildMachine(p.w, c));
    this.colMachines = p.cols.map((c) => buildMachine(p.h, c));
    this.rowCounts = new Array(p.h).fill(COUNT_CAP + 1);
    this.colCounts = new Array(p.w).fill(COUNT_CAP + 1);
    this.grid = new Int8Array(p.w * p.h).fill(UNKNOWN);
  }

  rowKnown(y: number, into: Int8Array): void {
    for (let x = 0; x < this.w; x++) into[x] = this.grid[y * this.w + x];
  }

  colKnown(x: number, into: Int8Array): void {
    for (let y = 0; y < this.h; y++) into[y] = this.grid[y * this.w + x];
  }

  // Propagate to a fixed point, starting from the given dirty lines.
  // line ids: 0..h-1 are rows, h..h+w-1 are columns.
  // Returns 'solved' | 'ok' | 'contradiction'.
  propagate(dirty: number[]): 'solved' | 'ok' | 'contradiction' {
    const { w, h } = this;
    const total = h + w;
    const inQueue = new Uint8Array(total);
    const queue: number[] = [];
    const push = (id: number) => {
      if (!inQueue[id]) {
        inQueue[id] = 1;
        queue.push(id);
      }
    };
    for (const id of dirty) push(id);
    const known = new Int8Array(Math.max(w, h));
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      if (id < h) {
        const y = id;
        this.rowKnown(y, known);
        const { forced, contradiction, placements } = analyseLine(
          this.rowMachines[y],
          known,
        );
        this.rowCounts[y] = placements;
        if (contradiction) return 'contradiction';
        for (let x = 0; x < w; x++) {
          if (forced[x] !== UNKNOWN && this.grid[y * w + x] === UNKNOWN) {
            this.grid[y * w + x] = forced[x];
            push(h + x);
          }
        }
      } else {
        const x = id - h;
        this.colKnown(x, known);
        const { forced, contradiction, placements } = analyseLine(
          this.colMachines[x],
          known,
        );
        this.colCounts[x] = placements;
        if (contradiction) return 'contradiction';
        for (let y = 0; y < h; y++) {
          if (forced[y] !== UNKNOWN && this.grid[y * w + x] === UNKNOWN) {
            this.grid[y * w + x] = forced[y];
            push(y);
          }
        }
      }
    }
    for (let i = 0; i < w * h; i++) if (this.grid[i] === UNKNOWN) return 'ok';
    return 'solved';
  }

  allLineIds(): number[] {
    return Array.from({ length: this.h + this.w }, (_, i) => i);
  }

  // Backtracking search. `nodes` is a shared counter; each recursive call
  // spends one. Returns the solved grid, or null when the budget is spent
  // or the puzzle has no solution under this grid.
  search(nodes: { n: number }): Int8Array | null {
    if (nodes.n-- <= 0) return null;
    const { w, h } = this;
    // pick the line with the fewest placements among lines still unknown.
    // bestCount starts at Infinity: counts are capped at COUNT_CAP + 1, so
    // starting at the cap would skip every line when all of them exceed
    // the cap, and wrongly report the puzzle solved with cells unknown.
    let bestId = -1;
    let bestCount = Infinity;
    for (let y = 0; y < h; y++) {
      if (this.rowCounts[y] >= bestCount) continue;
      let unknown = false;
      for (let x = 0; x < w; x++) {
        if (this.grid[y * w + x] === UNKNOWN) {
          unknown = true;
          break;
        }
      }
      if (unknown) {
        bestId = y;
        bestCount = this.rowCounts[y];
      }
    }
    for (let x = 0; x < w; x++) {
      if (this.colCounts[x] >= bestCount) continue;
      let unknown = false;
      for (let y = 0; y < h; y++) {
        if (this.grid[y * w + x] === UNKNOWN) {
          unknown = true;
          break;
        }
      }
      if (unknown) {
        bestId = h + x;
        bestCount = this.colCounts[x];
      }
    }
    if (bestId === -1) return this.grid; // nothing unknown: solved
    const known = new Int8Array(Math.max(w, h));
    if (bestCount <= COUNT_CAP) {
      // branch on each placement of the chosen line. Re-analyse it first:
      // the machine's scratch counts are from its last analysis, and the
      // search has overwritten them since, so refresh them from the
      // line's current known cells before enumerating.
      let placements: Int8Array[];
      let apply: (i: number) => number;
      if (bestId < h) {
        const y = bestId;
        this.rowKnown(y, known);
        analyseLine(this.rowMachines[y], known);
        placements = enumeratePlacements(this.rowMachines[y], known, COUNT_CAP);
        apply = (i: number) => y * w + i;
      } else {
        const x = bestId - h;
        this.colKnown(x, known);
        analyseLine(this.colMachines[x], known);
        placements = enumeratePlacements(this.colMachines[x], known, COUNT_CAP);
        apply = (i: number) => i * w + x;
      }
      for (const placement of placements) {
        const saved = this.grid.slice();
        const savedRow = this.rowCounts.slice();
        const savedCol = this.colCounts.slice();
        // only cells that were unknown actually change; only their crossing
        // lines need re-analysis
        const dirty = [bestId];
        for (let i = 0; i < placement.length; i++) {
          const cell = apply(i);
          if (this.grid[cell] === UNKNOWN) {
            this.grid[cell] = placement[i];
            if (bestId < h) dirty.push(h + i);
            else dirty.push(i);
          }
        }
        const r = this.propagate(dirty);
        if (r === 'solved') return this.grid;
        if (r === 'ok') {
          const res = this.search(nodes);
          if (res) return res;
        }
        this.grid = saved;
        this.rowCounts = savedRow;
        this.colCounts = savedCol;
      }
      return null;
    }
    // too many placements: branch on the first unknown cell of the line,
    // filled first
    let cell = -1;
    if (bestId < h) {
      const y = bestId;
      for (let x = 0; x < w; x++) {
        if (this.grid[y * w + x] === UNKNOWN) {
          cell = y * w + x;
          break;
        }
      }
    } else {
      const x = bestId - h;
      for (let y = 0; y < h; y++) {
        if (this.grid[y * w + x] === UNKNOWN) {
          cell = y * w + x;
          break;
        }
      }
    }
    for (const v of [FILLED, EMPTY]) {
      const saved = this.grid.slice();
      const savedRow = this.rowCounts.slice();
      const savedCol = this.colCounts.slice();
      this.grid[cell] = v;
      const dirty = [Math.floor(cell / w), h + (cell % w)];
      const r = this.propagate(dirty);
      if (r === 'solved') return this.grid;
      if (r === 'ok') {
        const res = this.search(nodes);
        if (res) return res;
      }
      this.grid = saved;
      this.rowCounts = savedRow;
      this.colCounts = savedCol;
    }
    return null;
  }
}

const SEARCH_NODES_SMALL = 400;
const SEARCH_NODES_BIG = 150;

// The big puzzles (60 or more a side) do not yield to line propagation
// plus backtracking: propagation determines almost nothing on them and the
// search tree is enormous, so they burn any budget without solving. Cap
// their search so they fail fast and cheaply instead of eating the wall
// budget the whole set shares. Smaller puzzles keep the full budget.
function nodeBudget(p: Puzzle): number {
  return Math.max(p.w, p.h) >= 60 ? SEARCH_NODES_BIG : SEARCH_NODES_SMALL;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const solver = new Solver(p);
  const r = solver.propagate(solver.allLineIds());
  if (r === 'solved') return solver.grid;
  if (r === 'ok') {
    const nodes = { n: nodeBudget(p) };
    const solved = solver.search(nodes);
    if (solved) return solved;
  }
  // unsolved: write the best grid we have, unknowns as empty, so the answer
  // is always well-formed
  const out = new Int8Array(p.w * p.h);
  for (let i = 0; i < out.length; i++) {
    out[i] = solver.grid[i] === FILLED ? FILLED : EMPTY;
  }
  return out;
}

function gridText(grid: Int8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(grid, puzzle.w, puzzle.h));
}
