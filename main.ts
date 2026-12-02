import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNK = 0;
const EMP = 1;
const FIL = 2;

const MAX_L = 80;
const MAX_K = 45;
const NEG_INF = -1e30;

const logF = new Float64Array((MAX_K + 1) * (MAX_L + 1));
const logB = new Float64Array((MAX_K + 1) * (MAX_L + 1));
const prefLogF = new Float64Array(MAX_L + 1);
const prefLogE = new Float64Array(MAX_L + 1);
const prefEmp = new Int32Array(MAX_L + 1);
const prefFil = new Int32Array(MAX_L + 1);
const outProb = new Float64Array(MAX_L);
const outHard = new Uint8Array(MAX_L);
const empLogAcc = new Float64Array(MAX_L);
const filLogAcc = new Float64Array(MAX_L);

const fwdB = new Uint8Array((MAX_K + 1) * (MAX_L + 1));
const bwdB = new Uint8Array((MAX_K + 1) * (MAX_L + 1));
const fillDiff = new Int32Array(MAX_L + 2);
const canEmpB = new Uint8Array(MAX_L);

let hardWork = 0;
let bpWork = 0;

function logAdd(a: number, b: number): number {
  if (a <= NEG_INF * 0.5) return b;
  if (b <= NEG_INF * 0.5) return a;
  return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b));
}

function hardLine(line: Uint8Array, len: number, clues: Int32Array): number {
  hardWork++;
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
    let ch = 0;
    for (let i = 0; i < len; i++) {
      if (line[i] === UNK) {
        outHard[i] = EMP;
        ch++;
      } else {
        outHard[i] = line[i]!;
      }
    }
    return ch;
  }
  for (let i = 0; i <= len; i++) fwdB[i] = prefFil[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const blen = clues[j - 1]!;
    const ro = j * stride;
    const po = (j - 1) * stride;
    fwdB[ro] = 0;
    for (let i = 1; i <= len; i++) {
      let ok = 0;
      if (line[i - 1] !== FIL && fwdB[ro + i - 1]) ok = 1;
      else if (i >= blen) {
        const p = i - blen;
        if (prefEmp[i] === prefEmp[p] && (p === 0 ? j === 1 : line[p - 1] !== FIL && fwdB[po + p - 1])) ok = 1;
      }
      fwdB[ro + i] = ok;
    }
  }
  if (!fwdB[k * stride + len]) return -1;

  const ko = k * stride;
  for (let i = 0; i <= len; i++) bwdB[ko + i] = prefFil[len] === prefFil[i] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const blen = clues[j]!;
    const ro = j * stride;
    const no = (j + 1) * stride;
    bwdB[ro + len] = 0;
    for (let i = len - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FIL && bwdB[ro + i + 1]) ok = 1;
      else if (i + blen <= len) {
        const end = i + blen;
        if (prefEmp[end] === prefEmp[i] && (end === len ? j === k - 1 : line[end] !== FIL && bwdB[no + end + 1])) ok = 1;
      }
      bwdB[ro + i] = ok;
    }
  }

  for (let i = 0; i <= len; i++) fillDiff[i] = 0;
  for (let i = 0; i < len; i++) canEmpB[i] = 0;

  for (let j = 0; j <= k; j++) {
    const off = j * stride;
    for (let i = 0; i < len; i++) {
      if (line[i] !== FIL && fwdB[off + i] && bwdB[off + i + 1]) canEmpB[i] = 1;
    }
  }
  for (let j = 0; j < k; j++) {
    const blen = clues[j]!;
    const po = j * stride;
    const no = (j + 1) * stride;
    for (let p = 0; p + blen <= len; p++) {
      const end = p + blen;
      if (prefEmp[end] !== prefEmp[p]) continue;
      if (!(p === 0 ? j === 0 : line[p - 1] !== FIL && fwdB[po + p - 1])) continue;
      if (!(end === len ? j === k - 1 : line[end] !== FIL && bwdB[no + end + 1])) continue;
      fillDiff[p]!++;
      fillDiff[end]!--;
      if (p > 0) canEmpB[p - 1] = 1;
      if (end < len) canEmpB[end] = 1;
    }
  }

  let acc = 0;
  let ch = 0;
  for (let i = 0; i < len; i++) {
    acc += fillDiff[i]!;
    const cf = acc > 0;
    const ce = canEmpB[i] === 1;
    if (!cf && !ce) return -1;
    const nv = cf && !ce ? FIL : !cf && ce ? EMP : UNK;
    if (line[i] === UNK && nv !== UNK) {
      outHard[i] = nv;
      ch++;
    } else {
      outHard[i] = line[i]!;
    }
  }
  return ch;
}

function bpLine(line: Uint8Array, priorP: Float64Array, len: number, clues: Int32Array): number {
  bpWork++;
  const k = clues.length;
  const stride = len + 1;
  prefEmp[0] = 0;
  prefFil[0] = 0;
  prefLogF[0] = 0;
  prefLogE[0] = 0;
  for (let i = 0; i < len; i++) {
    const v = line[i]!;
    prefEmp[i + 1] = prefEmp[i]! + (v === EMP ? 1 : 0);
    prefFil[i + 1] = prefFil[i]! + (v === FIL ? 1 : 0);
    let p = priorP[i]!;
    if (v === FIL) p = 1.0 - 1e-9;
    else if (v === EMP) p = 1e-9;
    else if (p < 1e-5) p = 1e-5;
    else if (p > 1.0 - 1e-5) p = 1.0 - 1e-5;
    prefLogF[i + 1] = prefLogF[i]! + Math.log(p);
    prefLogE[i + 1] = prefLogE[i]! + Math.log(1.0 - p);
  }
  if (k === 0) {
    if (prefFil[len]! > 0) return -1;
    let ch = 0;
    for (let i = 0; i < len; i++) {
      outProb[i] = 0.0;
      if (line[i] === UNK) {
        outHard[i] = EMP;
        ch++;
      } else {
        outHard[i] = line[i]!;
      }
    }
    return ch;
  }

  for (let i = 0; i <= len; i++) logF[i] = prefFil[i] === 0 ? prefLogE[i]! : NEG_INF;
  for (let j = 1; j <= k; j++) {
    const blen = clues[j - 1]!;
    const ro = j * stride;
    const po = (j - 1) * stride;
    logF[ro] = NEG_INF;
    for (let i = 1; i <= len; i++) {
      let val = NEG_INF;
      if (line[i - 1] !== FIL && logF[ro + i - 1]! > NEG_INF * 0.5) {
        val = logF[ro + i - 1]! + (prefLogE[i]! - prefLogE[i - 1]!);
      }
      if (i >= blen) {
        const p = i - blen;
        if (prefEmp[i] === prefEmp[p]) {
          const bw = prefLogF[i]! - prefLogF[p]!;
          if (p === 0) {
            if (j === 1) val = logAdd(val, bw);
          } else if (line[p - 1] !== FIL && logF[po + p - 1]! > NEG_INF * 0.5) {
            val = logAdd(val, logF[po + p - 1]! + (prefLogE[p]! - prefLogE[p - 1]!) + bw);
          }
        }
      }
      logF[ro + i] = val;
    }
  }
  if (logF[k * stride + len]! <= NEG_INF * 0.5) return -1;

  const ko = k * stride;
  for (let i = 0; i <= len; i++) {
    logB[ko + i] = prefFil[len] === prefFil[i] ? prefLogE[len]! - prefLogE[i]! : NEG_INF;
  }
  for (let j = k - 1; j >= 0; j--) {
    const blen = clues[j]!;
    const ro = j * stride;
    const no = (j + 1) * stride;
    logB[ro + len] = NEG_INF;
    for (let i = len - 1; i >= 0; i--) {
      let val = NEG_INF;
      if (line[i] !== FIL && logB[ro + i + 1]! > NEG_INF * 0.5) {
        val = logB[ro + i + 1]! + (prefLogE[i + 1]! - prefLogE[i]!);
      }
      if (i + blen <= len) {
        const end = i + blen;
        if (prefEmp[end] === prefEmp[i]) {
          const bw = prefLogF[end]! - prefLogF[i]!;
          if (end === len) {
            if (j === k - 1) val = logAdd(val, bw);
          } else if (line[end] !== FIL && logB[no + end + 1]! > NEG_INF * 0.5) {
            val = logAdd(val, bw + (prefLogE[end + 1]! - prefLogE[end]!) + logB[no + end + 1]!);
          }
        }
      }
      logB[ro + i] = val;
    }
  }

  for (let i = 0; i < len; i++) {
    empLogAcc[i] = NEG_INF;
    filLogAcc[i] = NEG_INF;
  }

  for (let j = 0; j <= k; j++) {
    const off = j * stride;
    for (let i = 0; i < len; i++) {
      if (line[i] !== FIL && logF[off + i]! > NEG_INF * 0.5 && logB[off + i + 1]! > NEG_INF * 0.5) {
        empLogAcc[i] = logAdd(empLogAcc[i]!, logF[off + i]! + (prefLogE[i + 1]! - prefLogE[i]!) + logB[off + i + 1]!);
      }
    }
  }

  for (let j = 0; j < k; j++) {
    const blen = clues[j]!;
    const po = j * stride;
    const no = (j + 1) * stride;
    for (let p = 0; p + blen <= len; p++) {
      const end = p + blen;
      if (prefEmp[end] !== prefEmp[p]) continue;
      let lw = NEG_INF;
      if (p === 0) {
        if (j === 0) lw = 0.0;
      } else if (line[p - 1] !== FIL && logF[po + p - 1]! > NEG_INF * 0.5) {
        lw = logF[po + p - 1]! + (prefLogE[p]! - prefLogE[p - 1]!);
      }
      if (lw <= NEG_INF * 0.5) continue;
      let rw = NEG_INF;
      if (end === len) {
        if (j === k - 1) rw = 0.0;
      } else if (line[end] !== FIL && logB[no + end + 1]! > NEG_INF * 0.5) {
        rw = prefLogE[end + 1]! - prefLogE[end]! + logB[no + end + 1]!;
      }
      if (rw <= NEG_INF * 0.5) continue;
      const bw = lw + (prefLogF[end]! - prefLogF[p]!) + rw;
      for (let t = p; t < end; t++) filLogAcc[t] = logAdd(filLogAcc[t]!, bw);
    }
  }

  let ch = 0;
  for (let i = 0; i < len; i++) {
    const hasF = filLogAcc[i]! > NEG_INF * 0.5;
    const hasE = empLogAcc[i]! > NEG_INF * 0.5;
    if (!hasF && !hasE) return -1;
    if (hasF && !hasE) {
      outProb[i] = 1.0;
      if (line[i] === UNK) {
        outHard[i] = FIL;
        ch++;
      } else {
        outHard[i] = line[i]!;
      }
    } else if (!hasF && hasE) {
      outProb[i] = 0.0;
      if (line[i] === UNK) {
        outHard[i] = EMP;
        ch++;
      } else {
        outHard[i] = line[i]!;
      }
    } else {
      outProb[i] = 1.0 / (1.0 + Math.exp(empLogAcc[i]! - filLogAcc[i]!));
      outHard[i] = line[i]!;
    }
  }
  return ch;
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
    return !t || t === '0' ? new Int32Array(0) : Int32Array.from(t.split(/\s+/).map(Number));
  };
  return {
    w,
    h,
    rows: lines.slice(1, 1 + h).map(parseClue),
    cols: lines.slice(1 + h, 1 + h + w).map(parseClue),
  };
}

function solvePuzzle(pz: Puzzle): Uint8Array {
  const { w, h, rows, cols } = pz;
  const n = w * h;
  const grid = new Uint8Array(n);
  const rowUnk = new Int32Array(h).fill(w);
  const colUnk = new Int32Array(w).fill(h);
  const trail = new Int32Array(n + 4);
  let trailTop = 0;
  let rem = n;

  const inQ = new Uint8Array(h + w);
  const q = new Int32Array(h + w + 4);
  const cap = q.length;
  const lineB = new Uint8Array(MAX_L);
  const priorB = new Float64Array(MAX_L);

  function assign(idx: number, val: number): void {
    const r = (idx / w) | 0;
    const c = idx - r * w;
    grid[idx] = val;
    rowUnk[r]!--;
    colUnk[c]!--;
    rem--;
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
      rem++;
    }
  }

  function propagate(initLines: number[] | null): boolean {
    let head = 0;
    let tail = 0;
    inQ.fill(0);
    if (!initLines) {
      for (let i = 0; i < h + w; i++) {
        q[tail++] = i;
        inQ[i] = 1;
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
      const id = q[head]!;
      head = (head + 1) % cap;
      inQ[id] = 0;
      if (id < h) {
        const r = id;
        const base = r * w;
        for (let c = 0; c < w; c++) lineB[c] = grid[base + c]!;
        const ch = hardLine(lineB, w, rows[r]!);
        if (ch < 0) return false;
        if (ch > 0) {
          for (let c = 0; c < w; c++) {
            const idx = base + c;
            if (grid[idx] === UNK && outHard[c] !== UNK) {
              assign(idx, outHard[c]!);
              if (!inQ[h + c]) {
                q[tail] = h + c;
                tail = (tail + 1) % cap;
                inQ[h + c] = 1;
              }
            }
          }
        }
      } else {
        const c = id - h;
        for (let r = 0; r < h; r++) lineB[r] = grid[r * w + c]!;
        const ch = hardLine(lineB, h, cols[c]!);
        if (ch < 0) return false;
        if (ch > 0) {
          for (let r = 0; r < h; r++) {
            const idx = r * w + c;
            if (grid[idx] === UNK && outHard[r] !== UNK) {
              assign(idx, outHard[r]!);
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

  function runBP(msgR2C: Float64Array, msgC2R: Float64Array, iters: number, damp: number): boolean {
    for (let it = 0; it < iters && rem > 0; it++) {
      const dirty: number[] = [];
      for (let r = 0; r < h; r++) {
        if (rowUnk[r] === 0) continue;
        const base = r * w;
        for (let c = 0; c < w; c++) {
          lineB[c] = grid[base + c]!;
          priorB[c] = msgC2R[base + c]!;
        }
        const ch = bpLine(lineB, priorB, w, rows[r]!);
        if (ch < 0) return false;
        for (let c = 0; c < w; c++) {
          const idx = base + c;
          if (grid[idx] === UNK && outHard[c] !== UNK) {
            assign(idx, outHard[c]!);
            dirty.push(h + c);
          }
          if (grid[idx] === UNK) {
            const post = outProb[c]!;
            const pr = priorB[c]!;
            const num = post * (1.0 - pr);
            const den = num + (1.0 - post) * pr;
            const cav = Math.max(0.005, Math.min(0.995, den > 0 ? num / den : 0.5));
            msgR2C[idx] = damp * msgR2C[idx]! + (1.0 - damp) * cav;
          } else {
            msgR2C[idx] = grid[idx] === FIL ? 0.9999 : 0.0001;
          }
        }
      }
      if (dirty.length && !propagate(dirty)) return false;

      const dirty2: number[] = [];
      for (let c = 0; c < w; c++) {
        if (colUnk[c] === 0) continue;
        for (let r = 0; r < h; r++) {
          const idx = r * w + c;
          lineB[r] = grid[idx]!;
          priorB[r] = msgR2C[idx]!;
        }
        const ch = bpLine(lineB, priorB, h, cols[c]!);
        if (ch < 0) return false;
        for (let r = 0; r < h; r++) {
          const idx = r * w + c;
          if (grid[idx] === UNK && outHard[r] !== UNK) {
            assign(idx, outHard[r]!);
            dirty2.push(r);
          }
          if (grid[idx] === UNK) {
            const post = outProb[r]!;
            const pr = priorB[r]!;
            const num = post * (1.0 - pr);
            const den = num + (1.0 - post) * pr;
            const cav = Math.max(0.005, Math.min(0.995, den > 0 ? num / den : 0.5));
            msgC2R[idx] = damp * msgC2R[idx]! + (1.0 - damp) * cav;
          } else {
            msgC2R[idx] = grid[idx] === FIL ? 0.9999 : 0.0001;
          }
        }
      }
      if (dirty2.length && !propagate(dirty2)) return false;
    }
    return true;
  }

  function luby(k: number): number {
    let m = 1;
    while ((1 << m) - 1 < k) m++;
    return k === (1 << m) - 1 ? 1 << (m - 1) : luby(k - (1 << (m - 1)) + 1);
  }

  function finishLubyDFS(msgR2C: Float64Array, msgC2R: Float64Array, maxHardAdd: number): boolean {
    const startHard = hardWork;
    const endHard = startHard + maxHardAdd;
    const baseMark = trailTop;
    const lw = new Float64Array(h + w).fill(1.0);
    let conflicts = 0;
    let confLim = 0;

    function propW(initLines: number[]): boolean {
      let head = 0;
      let tail = 0;
      inQ.fill(0);
      for (let i = 0; i < initLines.length; i++) {
        const id = initLines[i]!;
        if (!inQ[id]) {
          q[tail++] = id;
          inQ[id] = 1;
        }
      }
      while (head !== tail) {
        const id = q[head]!;
        head = (head + 1) % cap;
        inQ[id] = 0;
        if (id < h) {
          const r = id;
          const base = r * w;
          for (let c = 0; c < w; c++) lineB[c] = grid[base + c]!;
          const ch = hardLine(lineB, w, rows[r]!);
          if (ch < 0) {
            lw[id]! += 1.0;
            return false;
          }
          if (ch > 0) {
            for (let c = 0; c < w; c++) {
              const idx = base + c;
              if (grid[idx] === UNK && outHard[c] !== UNK) {
                assign(idx, outHard[c]!);
                if (!inQ[h + c]) {
                  q[tail] = h + c;
                  tail = (tail + 1) % cap;
                  inQ[h + c] = 1;
                }
              }
            }
          }
        } else {
          const c = id - h;
          for (let r = 0; r < h; r++) lineB[r] = grid[r * w + c]!;
          const ch = hardLine(lineB, h, cols[c]!);
          if (ch < 0) {
            lw[id]! += 1.0;
            return false;
          }
          if (ch > 0) {
            for (let r = 0; r < h; r++) {
              const idx = r * w + c;
              if (grid[idx] === UNK && outHard[r] !== UNK) {
                assign(idx, outHard[r]!);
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

    function dfs(flip: number): boolean {
      if (rem === 0) return true;
      if (hardWork >= endHard || conflicts >= confLim) return false;
      let bestIdx = -1;
      let bestScore = -1e18;
      let bestVal = FIL;
      for (let r = 0; r < h; r++) {
        const ru = rowUnk[r]!;
        if (ru === 0) continue;
        const rw = lw[r]!;
        const base = r * w;
        for (let c = 0; c < w; c++) {
          const idx = base + c;
          if (grid[idx] !== UNK) continue;
          const cu = colUnk[c]!;
          const cw = lw[h + c]!;
          const a = msgR2C[idx]!;
          const b = msgC2R[idx]!;
          const pf = a * b;
          const pe = (1.0 - a) * (1.0 - b);
          const p = pf / (pf + pe);
          const conf = p >= 0.5 ? p : 1.0 - p;
          const sc = (rw / ru + cw / cu) * 30.0 + conf * 10.0 - Math.min(ru, cu) * 1.5;
          if (sc > bestScore) {
            bestScore = sc;
            bestIdx = idx;
            bestVal = p >= 0.5 ? FIL : EMP;
          }
        }
      }
      if (bestIdx < 0) return false;
      const r = (bestIdx / w) | 0;
      const c = bestIdx - r * w;
      const v1 = flip ? (bestVal === FIL ? EMP : FIL) : bestVal;
      const v2 = v1 === FIL ? EMP : FIL;
      for (const v of [v1, v2]) {
        const mk = trailTop;
        assign(bestIdx, v);
        if (propW([r, h + c])) {
          if (dfs(flip)) return true;
        } else {
          conflicts++;
        }
        undo(mk);
        if (hardWork >= endHard || conflicts >= confLim) return false;
      }
      return false;
    }

    let ri = 1;
    while (hardWork < endHard) {
      conflicts = 0;
      confLim = luby(ri) * 32;
      if (dfs(ri % 4 === 0 ? 1 : 0)) return true;
      undo(baseMark);
      if (conflicts < confLim && hardWork < endHard) return false; // Proven UNSAT!
      ri++;
    }
    return false;
  }

  hardWork = 0;
  bpWork = 0;
  if (!propagate(null)) return grid;
  if (rem === 0) return grid;

  let bestGrid = grid.slice();
  let bestRem = rem;
  const rootMark = trailTop;

  const schedules = [
    { damp: 0.65, initIt: 18, stepIt: 3, batchFrac: 0.015, thresh: 0.98, seed: 0 },
    { damp: 0.55, initIt: 22, stepIt: 3, batchFrac: 0.008, thresh: 0.992, seed: 1 },
    { damp: 0.75, initIt: 24, stepIt: 4, batchFrac: 0.01, thresh: 0.985, seed: 2 },
    { damp: 0.48, initIt: 16, stepIt: 2, batchFrac: 0.006, thresh: 0.995, seed: 3 },
    { damp: 0.68, initIt: 20, stepIt: 3, batchFrac: 0.012, thresh: 0.99, seed: 4 },
  ];

  const maxBpWork = 95000;

  for (let si = 0; si < schedules.length && bpWork < maxBpWork; si++) {
    undo(rootMark);
    const { damp, initIt, stepIt, batchFrac, thresh, seed } = schedules[si]!;
    const msgR2C = new Float64Array(n).fill(0.5);
    const msgC2R = new Float64Array(n).fill(0.5);
    if (!runBP(msgR2C, msgC2R, initIt, damp)) continue;
    if (rem === 0) return grid;

    let ok = true;
    let triedMidDFS = false;
    for (let round = 0; round < 400 && rem > 0 && bpWork < maxBpWork; round++) {
      if (rem < bestRem) {
        bestRem = rem;
        bestGrid = grid.slice();
      }
      if (rem <= 260 && !triedMidDFS) {
        triedMidDFS = true;
        if (finishLubyDFS(msgR2C, msgC2R, 35000)) return grid;
      }
      if (rem <= 60) {
        if (finishLubyDFS(msgR2C, msgC2R, 45000)) return grid;
        ok = false;
        break;
      }

      const cands: { i: number; conf: number; val: number }[] = [];
      for (let i = 0; i < n; i++) {
        if (grid[i] !== UNK) continue;
        const a = msgR2C[i]!;
        const b = msgC2R[i]!;
        const pf = a * b;
        const pe = (1.0 - a) * (1.0 - b);
        const p = pf / (pf + pe);
        const conf = p >= 0.5 ? p : 1.0 - p;
        cands.push({ i, conf, val: p >= 0.5 ? FIL : EMP });
      }
      cands.sort((x, y) => y.conf - x.conf || x.i - y.i);
      // Only batch-fix high-confidence cells (>= thresh); if uncertain, fix just 1 cell (with deterministic seed tie-pick on retries)
      let targetFixes = 1;
      if (cands.length > 0 && cands[0]!.conf >= thresh) {
        targetFixes = Math.max(1, Math.min(cands.length, Math.floor(rem * batchFrac)));
      } else if (seed > 0 && cands.length > 1) {
        // Pick from top-4 uncertain candidates deterministically by seed to explore a distinct branch!
        const pick = (seed + round) % Math.min(4, cands.length);
        const tmp = cands[0]!;
        cands[0] = cands[pick]!;
        cands[pick] = tmp;
        if (seed >= 3 && round === 0) {
          cands[0]!.val = cands[0]!.val === FIL ? EMP : FIL;
        }
      }

      let fixed = 0;
      for (let j = 0; j < cands.length && fixed < targetFixes && rem > 0; j++) {
        const { i, conf, val } = cands[j]!;
        if (j > 0 && conf < thresh) break;
        if (grid[i] !== UNK) continue;
        const r = (i / w) | 0;
        const c = i - r * w;
        const mk = trailTop;
        assign(i, val);
        if (propagate([r, h + c])) {
          fixed++;
        } else {
          undo(mk);
          const opp = val === FIL ? EMP : FIL;
          assign(i, opp);
          if (!propagate([r, h + c])) {
            ok = false;
            break;
          }
          fixed++;
        }
      }
      if (!ok || rem === 0) break;
      if (!runBP(msgR2C, msgC2R, stepIt, damp)) {
        ok = false;
        break;
      }
    }
    if (ok && rem === 0) return grid;
  }

  return rem === 0 ? grid : bestGrid;
}

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const pz = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const sol = solvePuzzle(pz);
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
