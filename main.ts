import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states: 0 = unknown, 1 = empty (.), 2 = filled (#)
const UNK = 0;
const EMP = 1;
const FIL = 2;

const MAX_LEN = 80;
const MAX_CLUES = 45;
const fwd = new Uint8Array((MAX_CLUES + 1) * (MAX_LEN + 1));
const bwd = new Uint8Array((MAX_CLUES + 1) * (MAX_LEN + 1));
const prefEmp = new Int32Array(MAX_LEN + 1);
const prefFil = new Int32Array(MAX_LEN + 1);
const fillDiff = new Int32Array(MAX_LEN + 2);
const canEmp = new Uint8Array(MAX_LEN);
const lineBuf = new Uint8Array(MAX_LEN);
const outLine = new Uint8Array(MAX_LEN);

let workCount = 0;

function solveLine(line: Uint8Array, len: number, clues: Int32Array): number {
  workCount++;
  const k = clues.length;
  const stride = len + 1;

  prefEmp[0] = 0;
  prefFil[0] = 0;
  for (let i = 0; i < len; i++) {
    const v = line[i]!;
    prefEmp[i + 1] = prefEmp[i]! + (v === EMP ? 1 : 0);
    prefFil[i + 1] = prefFil[i]! + (v === FIL ? 1 : 0);
  }

  if (k === 0) {
    if (prefFil[len]! > 0) return -1;
    let changed = 0;
    for (let i = 0; i < len; i++) {
      if (line[i] === UNK) {
        outLine[i] = EMP;
        changed++;
      } else {
        outLine[i] = line[i]!;
      }
    }
    return changed;
  }

  // Forward DP: fwd[j * stride + i] = can first j clues fit in prefix [0..i-1]
  for (let i = 0; i <= len; i++) {
    fwd[i] = prefFil[i] === 0 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const blen = clues[j - 1]!;
    const rowOff = j * stride;
    const prevOff = (j - 1) * stride;
    fwd[rowOff] = 0;
    for (let i = 1; i <= len; i++) {
      let ok = 0;
      if (line[i - 1] !== FIL && fwd[rowOff + i - 1]) {
        ok = 1;
      } else if (i >= blen) {
        const p = i - blen;
        if (prefEmp[i] === prefEmp[p]) {
          if (p === 0) {
            if (j === 1) ok = 1;
          } else if (line[p - 1] !== FIL && fwd[prevOff + p - 1]) {
            ok = 1;
          }
        }
      }
      fwd[rowOff + i] = ok;
    }
  }

  if (!fwd[k * stride + len]) return -1;

  // Backward DP: bwd[j * stride + i] = can clues [j..k-1] fit in suffix [i..len-1]
  const kOff = k * stride;
  for (let i = 0; i <= len; i++) {
    bwd[kOff + i] = prefFil[len] === prefFil[i] ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const blen = clues[j]!;
    const rowOff = j * stride;
    const nextOff = (j + 1) * stride;
    bwd[rowOff + len] = 0;
    for (let i = len - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FIL && bwd[rowOff + i + 1]) {
        ok = 1;
      } else if (i + blen <= len) {
        const end = i + blen;
        if (prefEmp[end] === prefEmp[i]) {
          if (end === len) {
            if (j === k - 1) ok = 1;
          } else if (line[end] !== FIL && bwd[nextOff + end + 1]) {
            ok = 1;
          }
        }
      }
      bwd[rowOff + i] = ok;
    }
  }

  // Deduce possible FILLED and EMPTY for every cell
  for (let i = 0; i <= len; i++) fillDiff[i] = 0;
  for (let i = 0; i < len; i++) canEmp[i] = 0;

  // Empty transitions: cell i is empty between clue j-1 and clue j
  for (let j = 0; j <= k; j++) {
    const off = j * stride;
    for (let i = 0; i < len; i++) {
      if (line[i] !== FIL && fwd[off + i] && bwd[off + i + 1]) {
        canEmp[i] = 1;
      }
    }
  }

  // Block placements: clue j placed at [p .. p + blen - 1]
  for (let j = 0; j < k; j++) {
    const blen = clues[j]!;
    const prevOff = j * stride;
    const nextOff = (j + 1) * stride;
    for (let p = 0; p + blen <= len; p++) {
      const end = p + blen;
      if (prefEmp[end] !== prefEmp[p]) continue;
      const leftOk = p === 0 ? j === 0 : line[p - 1] !== FIL && fwd[prevOff + p - 1] === 1;
      if (!leftOk) continue;
      const rightOk = end === len ? j === k - 1 : line[end] !== FIL && bwd[nextOff + end + 1] === 1;
      if (!rightOk) continue;
      fillDiff[p]!++;
      fillDiff[end]!--;
      if (p > 0) canEmp[p - 1] = 1;
      if (end < len) canEmp[end] = 1;
    }
  }

  let acc = 0;
  let changed = 0;
  for (let i = 0; i < len; i++) {
    acc += fillDiff[i]!;
    const cf = acc > 0 ? 1 : 0;
    const ce = canEmp[i]!;
    if (!cf && !ce) return -1;
    const nv = cf && !ce ? FIL : !cf && ce ? EMP : UNK;
    if (line[i] === UNK && nv !== UNK) {
      outLine[i] = nv;
      changed++;
    } else {
      outLine[i] = line[i]!;
    }
  }
  return changed;
}

interface Puzzle {
  w: number;
  h: number;
  rows: Int32Array[];
  cols: Int32Array[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const parseClue = (l: string) => {
    const t = l.trim();
    if (!t || t === '0') return new Int32Array(0);
    return Int32Array.from(t.split(/\s+/).map(Number));
  };
  const rows = lines.slice(1, 1 + h).map(parseClue);
  const cols = lines.slice(1 + h, 1 + h + w).map(parseClue);
  return { w, h, rows, cols };
}

function solvePuzzle(pz: Puzzle, maxWork: number): Uint8Array {
  const { w, h, rows, cols } = pz;
  const n = w * h;
  const grid = new Uint8Array(n);
  const rowUnk = new Int32Array(h).fill(w);
  const colUnk = new Int32Array(w).fill(h);

  const inQ = new Uint8Array(h + w);
  const q = new Int32Array(h + w + 4);

  function propagate(
    g: Uint8Array,
    rU: Int32Array,
    cU: Int32Array,
    initLines: number[] | null
  ): number {
    let head = 0;
    let tail = 0;
    const cap = q.length;
    inQ.fill(0);
    if (initLines === null) {
      for (let r = 0; r < h; r++) {
        q[tail++] = r;
        inQ[r] = 1;
      }
      for (let c = 0; c < w; c++) {
        q[tail++] = h + c;
        inQ[h + c] = 1;
      }
    } else {
      for (let i = 0; i < initLines.length; i++) {
        const id = initLines[i]!;
        if (!inQ[id]) {
          q[tail++] = id;
          inQ[id] = 1;
        }
      }
    }

    let totalGained = 0;
    while (head !== tail) {
      const id = q[head]!;
      head = (head + 1) % cap;
      inQ[id] = 0;

      if (id < h) {
        const r = id;
        const base = r * w;
        for (let c = 0; c < w; c++) lineBuf[c] = g[base + c]!;
        const res = solveLine(lineBuf, w, rows[r]!);
        if (res < 0) return -1;
        if (res > 0) {
          for (let c = 0; c < w; c++) {
            if (g[base + c] === UNK && outLine[c] !== UNK) {
              g[base + c] = outLine[c]!;
              rU[r]!--;
              cU[c]!--;
              totalGained++;
              const cid = h + c;
              if (!inQ[cid]) {
                q[tail] = cid;
                tail = (tail + 1) % cap;
                inQ[cid] = 1;
              }
            }
          }
        }
      } else {
        const c = id - h;
        for (let r = 0; r < h; r++) lineBuf[r] = g[r * w + c]!;
        const res = solveLine(lineBuf, h, cols[c]!);
        if (res < 0) return -1;
        if (res > 0) {
          for (let r = 0; r < h; r++) {
            const idx = r * w + c;
            if (g[idx] === UNK && outLine[r] !== UNK) {
              g[idx] = outLine[r]!;
              rU[r]!--;
              cU[c]!--;
              totalGained++;
              if (!inQ[r]) {
                q[tail] = r;
                tail = (tail + 1) % cap;
                inQ[r] = 1;
              }
            }
          }
        }
      }
    }
    return totalGained;
  }

  workCount = 0;
  let solvedGrid: Uint8Array | null = null;
  let bestGrid = new Uint8Array(grid);
  let bestUnk = n;

  function countUnk(rU: Int32Array): number {
    let s = 0;
    for (let r = 0; r < h; r++) s += rU[r]!;
    return s;
  }

  function search(g: Uint8Array, rU: Int32Array, cU: Int32Array, depth: number): boolean {
    if (workCount >= maxWork) return false;
    let rem = countUnk(rU);
    if (rem < bestUnk) {
      bestUnk = rem;
      bestGrid = g.slice();
    }
    if (rem === 0) {
      solvedGrid = g;
      return true;
    }

    // Probing loop (FP1): find forced moves & common deductions, or pick best branch cell
    const probeOrder: number[] = [];
    for (let r = 0; r < h; r++) {
      if (rU[r] === 0) continue;
      const base = r * w;
      for (let c = 0; c < w; c++) {
        const idx = base + c;
        if (g[idx] !== UNK) continue;
        // Prefer frontier cells (adjacent to solved cells) and low-unknown lines
        let adj = 0;
        if (r > 0 && g[idx - w] !== UNK) adj++;
        if (r + 1 < h && g[idx + w] !== UNK) adj++;
        if (c > 0 && g[idx - 1] !== UNK) adj++;
        if (c + 1 < w && g[idx + 1] !== UNK) adj++;
        const prio = adj * 1000 - Math.min(rU[r]!, cU[c]!) * 10 - (rU[r]! + cU[c]!);
        probeOrder.push(prio * 10000 - idx);
      }
    }
    probeOrder.sort((a, b) => b - a);

    // Limit number of probes per node to keep work fast
    const maxProbes = Math.min(probeOrder.length, depth === 0 ? 120 : 40);
    let bestCell = -1;
    let bestScore = -1;
    let bestFirstVal = FIL;
    let bestG1: Uint8Array | null = null;
    let bestRU1: Int32Array | null = null;
    let bestCU1: Int32Array | null = null;
    let bestG2: Uint8Array | null = null;
    let bestRU2: Int32Array | null = null;
    let bestCU2: Int32Array | null = null;

    for (let pi = 0; pi < maxProbes; pi++) {
      if (workCount >= maxWork) return false;
      const encoded = probeOrder[pi]!;
      const idx = ((-encoded % 10000) + 10000) % 10000;
      if (g[idx] !== UNK) continue;
      const r = (idx / w) | 0;
      const c = idx - r * w;

      // Probe FIL
      const gF = g.slice();
      const rUF = rU.slice();
      const cUF = cU.slice();
      gF[idx] = FIL;
      rUF[r]!--;
      cUF[c]!--;
      const gainF = propagate(gF, rUF, cUF, [r, h + c]);

      if (gainF < 0) {
        // Must be EMP
        g[idx] = EMP;
        rU[r]!--;
        cU[c]!--;
        if (propagate(g, rU, cU, [r, h + c]) < 0) return false;
        return search(g, rU, cU, depth);
      }
      if (countUnk(rUF) === 0) {
        solvedGrid = gF;
        return true;
      }

      // Probe EMP
      const gE = g.slice();
      const rUE = rU.slice();
      const cUE = cU.slice();
      gE[idx] = EMP;
      rUE[r]!--;
      cUE[c]!--;
      const gainE = propagate(gE, rUE, cUE, [r, h + c]);

      if (gainE < 0) {
        // Must be FIL -> we already have gF!
        g.set(gF);
        rU.set(rUF);
        cU.set(cUF);
        return search(g, rU, cU, depth);
      }
      if (countUnk(rUE) === 0) {
        solvedGrid = gE;
        return true;
      }

      // Intersection deductions: any cell deduced identically in both branches!
      const dirty: number[] = [];
      let common = 0;
      for (let i = 0; i < n; i++) {
        if (g[i] === UNK && gF[i] !== UNK && gF[i] === gE[i]) {
          g[i] = gF[i]!;
          const ir = (i / w) | 0;
          const ic = i - ir * w;
          rU[ir]!--;
          cU[ic]!--;
          dirty.push(ir, h + ic);
          common++;
        }
      }
      if (common > 0) {
        if (propagate(g, rU, cU, dirty) < 0) return false;
        return search(g, rU, cU, depth);
      }

      const sc = (gainF + 1) * (gainE + 1) + gainF + gainE;
      if (sc > bestScore) {
        bestScore = sc;
        bestCell = idx;
        bestFirstVal = gainF >= gainE ? FIL : EMP;
        bestG1 = gainF >= gainE ? gF : gE;
        bestRU1 = gainF >= gainE ? rUF : rUE;
        bestCU1 = gainF >= gainE ? cUF : cUE;
        bestG2 = gainF >= gainE ? gE : gF;
        bestRU2 = gainF >= gainE ? rUE : rUF;
        bestCU2 = gainF >= gainE ? cUE : cUF;
      }
    }

    if (bestCell < 0) {
      // Fallback: pick first unknown cell
      for (let i = 0; i < n; i++) {
        if (g[i] === UNK) {
          bestCell = i;
          break;
        }
      }
      if (bestCell < 0) return false;
      const r = (bestCell / w) | 0;
      const c = bestCell - r * w;
      for (const v of [FIL, EMP]) {
        const gN = g.slice();
        const rUN = rU.slice();
        const cUN = cU.slice();
        gN[bestCell] = v;
        rUN[r]!--;
        cUN[c]!--;
        if (propagate(gN, rUN, cUN, [r, h + c]) >= 0 && search(gN, rUN, cUN, depth + 1)) {
          return true;
        }
      }
      return false;
    }

    if (bestG1 && search(bestG1, bestRU1!, bestCU1!, depth + 1)) return true;
    if (bestG2 && search(bestG2, bestRU2!, bestCU2!, depth + 1)) return true;
    return false;
  }

  if (propagate(grid, rowUnk, colUnk, null) >= 0) {
    search(grid, rowUnk, colUnk, 0);
  }
  return solvedGrid ?? bestGrid;
}

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const pz = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const sol = solvePuzzle(pz, 120000);
  const lines: string[] = [];
  for (let r = 0; r < pz.h; r++) {
    let s = '';
    const base = r * pz.w;
    for (let c = 0; c < pz.w; c++) s += sol[base + c] === FIL ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
}
