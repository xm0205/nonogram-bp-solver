import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNK = 0;
const EMP = 1;
const FIL = 2;

const MAX_LEN = 80;
const MAX_CLUES = 45;
const fwd = new Float64Array((MAX_CLUES + 1) * (MAX_LEN + 1));
const bwd = new Float64Array((MAX_CLUES + 1) * (MAX_LEN + 1));
const prefEmp = new Int32Array(MAX_LEN + 1);
const prefFil = new Int32Array(MAX_LEN + 1);
const fillDiff = new Int32Array(MAX_LEN + 2);
const canEmp = new Uint8Array(MAX_LEN);
const empCnt = new Float64Array(MAX_LEN);
const lineProb = new Float64Array(MAX_LEN);
const lineBuf = new Uint8Array(MAX_LEN);
const outLine = new Uint8Array(MAX_LEN);

let workCount = 0;
let lastLineTotal = 1.0;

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
      lineProb[i] = 0;
      if (line[i] === UNK) {
        outLine[i] = EMP;
        changed++;
      } else {
        outLine[i] = line[i]!;
      }
    }
    lastLineTotal = 1.0;
    return changed;
  }

  // Forward counting DP
  for (let i = 0; i <= len; i++) {
    fwd[i] = prefFil[i] === 0 ? 1.0 : 0.0;
  }
  for (let j = 1; j <= k; j++) {
    const blen = clues[j - 1]!;
    const rowOff = j * stride;
    const prevOff = (j - 1) * stride;
    fwd[rowOff] = 0.0;
    for (let i = 1; i <= len; i++) {
      let ways = 0.0;
      if (line[i - 1] !== FIL) ways += fwd[rowOff + i - 1]!;
      if (i >= blen) {
        const p = i - blen;
        if (prefEmp[i] === prefEmp[p]) {
          if (p === 0) {
            if (j === 1) ways += 1.0;
          } else if (line[p - 1] !== FIL) {
            ways += fwd[prevOff + p - 1]!;
          }
        }
      }
      fwd[rowOff + i] = ways;
    }
  }

  const total = fwd[k * stride + len]!;
  if (total === 0.0) return -1;
  lastLineTotal = total;

  // Backward counting DP
  const kOff = k * stride;
  for (let i = 0; i <= len; i++) {
    bwd[kOff + i] = prefFil[len] === prefFil[i] ? 1.0 : 0.0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const blen = clues[j]!;
    const rowOff = j * stride;
    const nextOff = (j + 1) * stride;
    bwd[rowOff + len] = 0.0;
    for (let i = len - 1; i >= 0; i--) {
      let ways = 0.0;
      if (line[i] !== FIL) ways += bwd[rowOff + i + 1]!;
      if (i + blen <= len) {
        const end = i + blen;
        if (prefEmp[end] === prefEmp[i]) {
          if (end === len) {
            if (j === k - 1) ways += 1.0;
          } else if (line[end] !== FIL) {
            ways += bwd[nextOff + end + 1]!;
          }
        }
      }
      bwd[rowOff + i] = ways;
    }
  }

  for (let i = 0; i <= len; i++) fillDiff[i] = 0;
  for (let i = 0; i < len; i++) {
    canEmp[i] = 0;
    empCnt[i] = 0.0;
  }

  // Empty transitions + exact count of completions where cell i is EMPTY
  for (let j = 0; j <= k; j++) {
    const off = j * stride;
    for (let i = 0; i < len; i++) {
      if (line[i] !== FIL) {
        const w = fwd[off + i]! * bwd[off + i + 1]!;
        if (w > 0.0) {
          canEmp[i] = 1;
          empCnt[i]! += w;
        }
      }
    }
  }

  // Block placements: exact reachability for FILLED + separator EMPTY count
  for (let j = 0; j < k; j++) {
    const blen = clues[j]!;
    const prevOff = j * stride;
    const nextOff = (j + 1) * stride;
    for (let p = 0; p + blen <= len; p++) {
      const end = p + blen;
      if (prefEmp[end] !== prefEmp[p]) continue;
      const lw = p === 0 ? (j === 0 ? 1.0 : 0.0) : (line[p - 1] !== FIL ? fwd[prevOff + p - 1]! : 0.0);
      if (lw === 0.0) continue;
      const rw = end === len ? (j === k - 1 ? 1.0 : 0.0) : (line[end] !== FIL ? bwd[nextOff + end + 1]! : 0.0);
      if (rw === 0.0) continue;
      fillDiff[p]!++;
      fillDiff[end]!--;
      const bw = lw * rw;
      if (p > 0) {
        canEmp[p - 1] = 1;
        empCnt[p - 1]! += bw;
      }
      if (end < len) {
        canEmp[end] = 1;
        // Note: separator after block j is counted once via p>0 of block j+1 or empty transitions,
        // wait: if end < len and next block starts at end+1, empCnt[end] is counted in block j+1's p-1!
        // To avoid double-counting, don't add to empCnt[end] unless j === k-1 (where no next block exists)
        if (j === k - 1) empCnt[end]! += bw;
      }
    }
  }

  const invTotal = 1.0 / total;
  let acc = 0;
  let changed = 0;
  for (let i = 0; i < len; i++) {
    acc += fillDiff[i]!;
    const cf = acc > 0 ? 1 : 0;
    const ce = canEmp[i]!;
    if (!cf && !ce) return -1;
    if (cf && !ce) {
      lineProb[i] = 1.0;
      if (line[i] === UNK) {
        outLine[i] = FIL;
        changed++;
      } else {
        outLine[i] = line[i]!;
      }
    } else if (!cf && ce) {
      lineProb[i] = 0.0;
      if (line[i] === UNK) {
        outLine[i] = EMP;
        changed++;
      } else {
        outLine[i] = line[i]!;
      }
    } else {
      let pe = empCnt[i]! * invTotal;
      if (pe < 0.001) pe = 0.001;
      else if (pe > 0.999) pe = 0.999;
      lineProb[i] = 1.0 - pe;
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

function luby(i: number): number {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

function solvePuzzle(pz: Puzzle, maxWork: number): Uint8Array {
  const { w, h, rows, cols } = pz;
  const n = w * h;
  const grid = new Uint8Array(n);
  const rowUnk = new Int32Array(h).fill(w);
  const colUnk = new Int32Array(w).fill(h);
  const rowProb = new Float64Array(n).fill(0.5);
  const colProb = new Float64Array(n).fill(0.5);
  const lineLogT = new Float64Array(h + w).fill(50.0);
  const lineWeight = new Float64Array(h + w).fill(1.0);

  const trail = new Int32Array(n + 4);
  let trailTop = 0;
  let remUnk = n;

  const inQ = new Uint8Array(h + w);
  const q = new Int32Array(h + w + 4);
  const cap = q.length;

  function assign(idx: number, val: number): void {
    const r = (idx / w) | 0;
    const c = idx - r * w;
    grid[idx] = val;
    rowUnk[r]!--;
    colUnk[c]!--;
    remUnk--;
    trail[trailTop++] = idx;
  }

  function undo(mark: number): void {
    while (trailTop > mark) {
      const idx = trail[--trailTop]!;
      const r = (idx / w) | 0;
      const c = idx - r * w;
      grid[idx] = UNK;
      rowUnk[r]!++;
      colUnk[c]!++;
      remUnk++;
    }
  }

  function propagate(initLines: number[] | null, updateProbs: boolean): boolean {
    let head = 0;
    let tail = 0;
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

    while (head !== tail) {
      let bestPos = head;
      let bestMetric = 1e18;
      let p = head;
      let steps = 0;
      while (p !== tail && steps < 16) {
        const lid = q[p]!;
        const m = lineLogT[lid]!;
        if (m < bestMetric) {
          bestMetric = m;
          bestPos = p;
          if (m <= 1.0) break;
        }
        p = (p + 1) % cap;
        steps++;
      }
      const id = q[bestPos]!;
      q[bestPos] = q[head]!;
      head = (head + 1) % cap;
      inQ[id] = 0;

      if (id < h) {
        const r = id;
        const base = r * w;
        for (let c = 0; c < w; c++) lineBuf[c] = grid[base + c]!;
        const res = solveLine(lineBuf, w, rows[r]!);
        if (res < 0) {
          lineWeight[id]! += 1.0;
          return false;
        }
        if (updateProbs) {
          lineLogT[id] = Math.log(lastLineTotal);
          for (let c = 0; c < w; c++) rowProb[base + c] = lineProb[c]!;
        }
        if (res > 0) {
          for (let c = 0; c < w; c++) {
            const idx = base + c;
            if (grid[idx] === UNK && outLine[c] !== UNK) {
              assign(idx, outLine[c]!);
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
        for (let r = 0; r < h; r++) lineBuf[r] = grid[r * w + c]!;
        const res = solveLine(lineBuf, h, cols[c]!);
        if (res < 0) {
          lineWeight[id]! += 1.0;
          return false;
        }
        if (updateProbs) {
          lineLogT[id] = Math.log(lastLineTotal);
          for (let r = 0; r < h; r++) colProb[r * w + c] = lineProb[r]!;
        }
        if (res > 0) {
          for (let r = 0; r < h; r++) {
            const idx = r * w + c;
            if (grid[idx] === UNK && outLine[r] !== UNK) {
              assign(idx, outLine[r]!);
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
    return true;
  }

  workCount = 0;
  if (!propagate(null, true)) return grid;
  if (remUnk === 0) return grid;

  let bestGrid = grid.slice();
  let bestUnk = remUnk;

  // Phase 2: Smart Root Probing (test unlikely value first on most confident cells!)
  {
    const tried = new Uint8Array(n);
    let probes = 0;
    while (remUnk > 0 && workCount < maxWork * 0.3 && probes < 80) {
      let bestIdx = -1;
      let bestScore = -1e18;
      let bestUnlikely = FIL;
      for (let i = 0; i < n; i++) {
        if (grid[i] !== UNK || tried[i]) continue;
        const r = (i / w) | 0;
        const c = i - r * w;
        const pr = rowProb[i]!;
        const pc = colProb[i]!;
        const pf = pr * pc;
        const pe = (1.0 - pr) * (1.0 - pc);
        const p = pf / (pf + pe);
        const conf = p >= 0.5 ? p : 1.0 - p;
        const sc = conf * 100.0 - Math.min(lineLogT[r]!, lineLogT[h + c]!) * 2.0;
        if (sc > bestScore) {
          bestScore = sc;
          bestIdx = i;
          bestUnlikely = p >= 0.5 ? EMP : FIL;
        }
      }
      if (bestIdx < 0) break;
      tried[bestIdx] = 1;
      probes++;
      const r = (bestIdx / w) | 0;
      const c = bestIdx - r * w;
      const m = trailTop;
      assign(bestIdx, bestUnlikely);
      const ok = propagate([r, h + c], false);
      if (ok && remUnk === 0) return grid;
      undo(m);
      if (!ok) {
        const forced = bestUnlikely === FIL ? EMP : FIL;
        assign(bestIdx, forced);
        if (!propagate([r, h + c], true)) return bestGrid;
        if (remUnk === 0) return grid;
        tried.fill(0);
        probes = 0;
      }
    }
  }

  if (remUnk < bestUnk) {
    bestUnk = remUnk;
    bestGrid = grid.slice();
  }

  // Phase 3: Exact-Posterior + dom/wdeg Backtracking with Luby Restarts
  function pickCell(): [number, number] {
    let bestIdx = -1;
    let bestScore = -1e18;
    let bestVal = FIL;
    for (let r = 0; r < h; r++) {
      const ru = rowUnk[r]!;
      if (ru === 0) continue;
      const rw = lineWeight[r]!;
      const rlt = lineLogT[r]!;
      const base = r * w;
      for (let c = 0; c < w; c++) {
        const idx = base + c;
        if (grid[idx] !== UNK) continue;
        const cu = colUnk[c]!;
        const cw = lineWeight[h + c]!;
        const clt = lineLogT[h + c]!;
        const pr = rowProb[idx]!;
        const pc = colProb[idx]!;
        const pf = pr * pc;
        const pe = (1.0 - pr) * (1.0 - pc);
        const p = pf / (pf + pe);
        const conf = p >= 0.5 ? p : 1.0 - p;
        const score = conf * 50.0 + (rw / ru + cw / cu) * 20.0 - Math.min(rlt, clt) * 1.5;
        if (score > bestScore) {
          bestScore = score;
          bestIdx = idx;
          bestVal = p >= 0.5 ? FIL : EMP;
        }
      }
    }
    return [bestIdx, bestVal];
  }

  let conflicts = 0;
  let conflictLimit = 0;

  function dfs(phaseFlip: number): boolean {
    if (remUnk < bestUnk) {
      bestUnk = remUnk;
      bestGrid = grid.slice();
    }
    if (remUnk === 0) return true;
    if (workCount >= maxWork || conflicts >= conflictLimit) return false;

    const [idx, prefVal] = pickCell();
    if (idx < 0) return false;
    const r = (idx / w) | 0;
    const c = idx - r * w;

    const v1 = phaseFlip ? (prefVal === FIL ? EMP : FIL) : prefVal;
    const v2 = v1 === FIL ? EMP : FIL;

    const mark1 = trailTop;
    assign(idx, v1);
    if (propagate([r, h + c], true)) {
      if (dfs(phaseFlip)) return true;
    } else {
      conflicts++;
    }
    undo(mark1);

    if (workCount >= maxWork || conflicts >= conflictLimit) return false;

    const mark2 = trailTop;
    assign(idx, v2);
    if (propagate([r, h + c], true)) {
      if (dfs(phaseFlip)) return true;
    } else {
      conflicts++;
    }
    undo(mark2);

    return false;
  }

  let restartIdx = 1;
  const searchRoot = trailTop;
  while (workCount < maxWork && remUnk > 0) {
    conflicts = 0;
    conflictLimit = luby(restartIdx) * 32;
    const flip = restartIdx % 5 === 0 ? 1 : 0;
    if (dfs(flip)) return grid;
    undo(searchRoot);
    // Restore root probabilities
    propagate(null, true);
    if (restartIdx % 4 === 0) {
      for (let i = 0; i < h + w; i++) lineWeight[i] = 1.0 + (lineWeight[i]! - 1.0) * 0.85;
    }
    restartIdx++;
  }

  return remUnk === 0 ? grid : bestGrid;
}

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const pz = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const sol = solvePuzzle(pz, 200000);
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
