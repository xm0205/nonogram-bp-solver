import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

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

  // Forward DP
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

  // Backward DP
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

  for (let i = 0; i <= len; i++) fillDiff[i] = 0;
  for (let i = 0; i < len; i++) canEmp[i] = 0;

  for (let j = 0; j <= k; j++) {
    const off = j * stride;
    for (let i = 0; i < len; i++) {
      if (line[i] !== FIL && fwd[off + i] && bwd[off + i + 1]) {
        canEmp[i] = 1;
      }
    }
  }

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
  rowSum: Int32Array;
  colSum: Int32Array;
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
  const rowSum = new Int32Array(h);
  const colSum = new Int32Array(w);
  for (let r = 0; r < h; r++) {
    let s = 0;
    for (let i = 0; i < rows[r]!.length; i++) s += rows[r]![i]!;
    rowSum[r] = s;
  }
  for (let c = 0; c < w; c++) {
    let s = 0;
    for (let i = 0; i < cols[c]!.length; i++) s += cols[c]![i]!;
    colSum[c] = s;
  }
  return { w, h, rows, cols, rowSum, colSum };
}

function luby(i: number): number {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

function solvePuzzle(pz: Puzzle, maxWork: number): Uint8Array {
  const { w, h, rows, cols, rowSum, colSum } = pz;
  const n = w * h;
  const grid = new Uint8Array(n);
  const rowUnk = new Int32Array(h).fill(w);
  const colUnk = new Int32Array(w).fill(h);
  const rowFil = new Int32Array(h);
  const colFil = new Int32Array(w);
  const trail = new Int32Array(n + 4);
  let trailTop = 0;
  let remUnk = n;

  const lineWeight = new Float64Array(h + w).fill(1.0);
  const inQ = new Uint8Array(h + w);
  const q = new Int32Array(h + w + 4);
  const cap = q.length;

  function assign(idx: number, val: number): void {
    const r = (idx / w) | 0;
    const c = idx - r * w;
    grid[idx] = val;
    rowUnk[r]!--;
    colUnk[c]!--;
    if (val === FIL) {
      rowFil[r]!++;
      colFil[c]!++;
    }
    remUnk--;
    trail[trailTop++] = idx;
  }

  function undo(mark: number): void {
    while (trailTop > mark) {
      const idx = trail[--trailTop]!;
      const val = grid[idx]!;
      const r = (idx / w) | 0;
      const c = idx - r * w;
      grid[idx] = UNK;
      rowUnk[r]!++;
      colUnk[c]!++;
      if (val === FIL) {
        rowFil[r]!--;
        colFil[c]!--;
      }
      remUnk++;
    }
  }

  function propagate(initLines: number[] | null): boolean {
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
      // Pick queued line with smallest unknown count (MRV propagation)
      let bestPos = head;
      let bestU = 9999;
      let p = head;
      let steps = 0;
      while (p !== tail && steps < 12) {
        const lid = q[p]!;
        const u = lid < h ? rowUnk[lid]! : colUnk[lid - h]!;
        if (u < bestU) {
          bestU = u;
          bestPos = p;
          if (u <= 2) break;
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
  if (!propagate(null)) return grid;
  if (remUnk === 0) return grid;

  let bestGrid = grid.slice();
  let bestUnk = remUnk;
  const rootMark = trailTop;

  // Quick root probing: peel off forced cells without wasting time on multi-solution regions
  {
    let stale = 0;
    while (remUnk > 0 && workCount < maxWork * 0.25 && stale < 25) {
      let bestIdx = -1;
      let bestPrio = -1e9;
      for (let r = 0; r < h; r++) {
        if (rowUnk[r] === 0) continue;
        const base = r * w;
        const ru = rowUnk[r]!;
        for (let c = 0; c < w; c++) {
          const idx = base + c;
          if (grid[idx] !== UNK) continue;
          const cu = colUnk[c]!;
          let adj = 0;
          if (r > 0 && grid[idx - w] !== UNK) adj++;
          if (r + 1 < h && grid[idx + w] !== UNK) adj++;
          if (c > 0 && grid[idx - 1] !== UNK) adj++;
          if (c + 1 < w && grid[idx + 1] !== UNK) adj++;
          const pr = (lineWeight[r]! + lineWeight[h + c]!) * 200 + adj * 40 - Math.min(ru, cu) * 8 - (ru + cu);
          if (pr > bestPrio) {
            bestPrio = pr;
            bestIdx = idx;
          }
        }
      }
      if (bestIdx < 0) break;
      const r = (bestIdx / w) | 0;
      const c = bestIdx - r * w;

      const m1 = trailTop;
      assign(bestIdx, FIL);
      const okF = propagate([r, h + c]);
      if (okF && remUnk === 0) return grid;
      undo(m1);

      if (!okF) {
        assign(bestIdx, EMP);
        if (!propagate([r, h + c])) return bestGrid;
        if (remUnk === 0) return grid;
        stale = 0;
        continue;
      }

      const m2 = trailTop;
      assign(bestIdx, EMP);
      const okE = propagate([r, h + c]);
      if (okE && remUnk === 0) return grid;
      undo(m2);

      if (!okE) {
        assign(bestIdx, FIL);
        if (!propagate([r, h + c])) return bestGrid;
        if (remUnk === 0) return grid;
        stale = 0;
        continue;
      }

      stale++;
      // Slightly demote this cell's lines? No, just break if probing isn't yielding contradictions
      break;
    }
  }

  if (remUnk < bestUnk) {
    bestUnk = remUnk;
    bestGrid = grid.slice();
  }

  // Pick variable using dom/wdeg + frontier adjacency
  function pickCell(): number {
    let bestIdx = -1;
    let bestScore = -1e18;
    for (let r = 0; r < h; r++) {
      const ru = rowUnk[r]!;
      if (ru === 0) continue;
      const rw = lineWeight[r]!;
      const base = r * w;
      for (let c = 0; c < w; c++) {
        const idx = base + c;
        if (grid[idx] !== UNK) continue;
        const cu = colUnk[c]!;
        const cw = lineWeight[h + c]!;
        let adj = 0;
        if (r > 0 && grid[idx - w] !== UNK) adj++;
        if (r + 1 < h && grid[idx + w] !== UNK) adj++;
        if (c > 0 && grid[idx - 1] !== UNK) adj++;
        if (c + 1 < w && grid[idx + 1] !== UNK) adj++;
        const score = (rw / ru + cw / cu) * 100 + adj * 4 - Math.min(ru, cu) * 0.5;
        if (score > bestScore) {
          bestScore = score;
          bestIdx = idx;
        }
      }
    }
    return bestIdx;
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

    const idx = pickCell();
    if (idx < 0) return false;
    const r = (idx / w) | 0;
    const c = idx - r * w;

    // Value ordering: prefer FIL if remaining fill density >= 0.5
    const rRemF = rowSum[r]! - rowFil[r]!;
    const cRemF = colSum[c]! - colFil[c]!;
    const dens = rRemF / rowUnk[r]! + cRemF / colUnk[c]!;
    let v1 = dens >= 1.0 ? FIL : EMP;
    if (phaseFlip) v1 = v1 === FIL ? EMP : FIL;
    const v2 = v1 === FIL ? EMP : FIL;

    const mark1 = trailTop;
    assign(idx, v1);
    if (propagate([r, h + c])) {
      if (dfs(phaseFlip)) return true;
    } else {
      conflicts++;
    }
    undo(mark1);

    if (workCount >= maxWork || conflicts >= conflictLimit) return false;

    const mark2 = trailTop;
    assign(idx, v2);
    if (propagate([r, h + c])) {
      if (dfs(phaseFlip)) return true;
    } else {
      conflicts++;
    }
    undo(mark2);

    return false;
  }

  // Luby restart loop
  let restartIdx = 1;
  const searchRoot = trailTop;
  while (workCount < maxWork && remUnk > 0) {
    conflicts = 0;
    conflictLimit = luby(restartIdx) * 32;
    const flip = restartIdx % 4 === 0 ? 1 : 0;
    if (dfs(flip)) return grid;
    undo(searchRoot);
    // Gentle weight decay every few restarts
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
