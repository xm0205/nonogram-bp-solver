import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const ID = process.env.MAKEFUN_INPUT_DIR ?? '/input', OD = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ML = 80, MK = 45, NI = -1e30, LN = Math.log, EX = Math.exp, LP = Math.log1p;
const lF = new Float64Array((MK + 1) * (ML + 1)), lB = new Float64Array((MK + 1) * (ML + 1));
const pLF = new Float64Array(ML + 1), pLE = new Float64Array(ML + 1), pE = new Int32Array(ML + 1), pF = new Int32Array(ML + 1);
const oP = new Float64Array(ML), oH = new Uint8Array(ML), eA = new Float64Array(ML), fA = new Float64Array(ML);
const fB = new Uint8Array((MK + 1) * (ML + 1)), bB = new Uint8Array((MK + 1) * (ML + 1)), fD = new Int32Array(ML + 2), cE = new Uint8Array(ML);
let hW = 0, bW = 0;
const lA = (a, b) => a <= NI * .5 ? b : b <= NI * .5 ? a : a > b ? a + LP(EX(b - a)) : b + LP(EX(a - b));
function hL(ln, L, cl) {
  hW++; const k = cl.length, st = L + 1; pE[0] = pF[0] = 0;
  for (let i = 0; i < L; i++) { const v = ln[i]; pE[i + 1] = pE[i] + (v === 1 ? 1 : 0); pF[i + 1] = pF[i] + (v === 2 ? 1 : 0); }
  if (!k) { if (pF[L]) return -1; let c = 0; for (let i = 0; i < L; i++) if (!ln[i]) { oH[i] = 1; c++; } else oH[i] = ln[i]; return c; }
  for (let i = 0; i <= L; i++) fB[i] = pF[i] ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const bl = cl[j - 1], ro = j * st, po = ro - st; fB[ro] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (ln[i - 1] !== 2 && fB[ro + i - 1]) ok = 1;
      else if (i >= bl) { const p = i - bl; if (pE[i] === pE[p] && (!p ? j === 1 : ln[p - 1] !== 2 && fB[po + p - 1])) ok = 1; }
      fB[ro + i] = ok;
    }
  }
  if (!fB[k * st + L]) return -1;
  const ko = k * st;
  for (let i = 0; i <= L; i++) bB[ko + i] = pF[L] === pF[i] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const bl = cl[j], ro = j * st, no = ro + st; bB[ro + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (ln[i] !== 2 && bB[ro + i + 1]) ok = 1;
      else if (i + bl <= L) { const e = i + bl; if (pE[e] === pE[i] && (e === L ? j === k - 1 : ln[e] !== 2 && bB[no + e + 1])) ok = 1; }
      bB[ro + i] = ok;
    }
  }
  fD.fill(0, 0, L + 1); cE.fill(0, 0, L);
  for (let j = 0; j <= k; j++) { const o = j * st; for (let i = 0; i < L; i++) if (ln[i] !== 2 && fB[o + i] && bB[o + i + 1]) cE[i] = 1; }
  for (let j = 0; j < k; j++) {
    const bl = cl[j], po = j * st, no = po + st;
    for (let p = 0; p + bl <= L; p++) {
      const e = p + bl;
      if (pE[e] !== pE[p] || !(!p ? !j : ln[p - 1] !== 2 && fB[po + p - 1]) || !(e === L ? j === k - 1 : ln[e] !== 2 && bB[no + e + 1])) continue;
      fD[p]++; fD[e]--; if (p) cE[p - 1] = 1; if (e < L) cE[e] = 1;
    }
  }
  let a = 0, c = 0;
  for (let i = 0; i < L; i++) {
    a += fD[i]; const cf = a > 0, ce = cE[i] === 1; if (!cf && !ce) return -1;
    const nv = cf && !ce ? 2 : !cf && ce ? 1 : 0;
    if (!ln[i] && nv) { oH[i] = nv; c++; } else oH[i] = ln[i];
  }
  return c;
}
function bL(ln, pr, L, cl) {
  bW++; const k = cl.length, st = L + 1; pE[0] = pF[0] = pLF[0] = pLE[0] = 0;
  for (let i = 0; i < L; i++) {
    const v = ln[i]; pE[i + 1] = pE[i] + (v === 1 ? 1 : 0); pF[i + 1] = pF[i] + (v === 2 ? 1 : 0);
    let p = v === 2 ? 1 - 1e-9 : v === 1 ? 1e-9 : pr[i] < 1e-5 ? 1e-5 : pr[i] > 1 - 1e-5 ? 1 - 1e-5 : pr[i];
    pLF[i + 1] = pLF[i] + LN(p); pLE[i + 1] = pLE[i] + LN(1 - p);
  }
  if (!k) { if (pF[L]) return -1; let c = 0; for (let i = 0; i < L; i++) { oP[i] = 0; if (!ln[i]) { oH[i] = 1; c++; } else oH[i] = ln[i]; } return c; }
  for (let i = 0; i <= L; i++) lF[i] = pF[i] ? NI : pLE[i];
  for (let j = 1; j <= k; j++) {
    const bl = cl[j - 1], ro = j * st, po = ro - st; lF[ro] = NI;
    for (let i = 1; i <= L; i++) {
      let v = NI;
      if (ln[i - 1] !== 2 && lF[ro + i - 1] > NI * .5) v = lF[ro + i - 1] + pLE[i] - pLE[i - 1];
      if (i >= bl) {
        const p = i - bl;
        if (pE[i] === pE[p]) {
          const w = pLF[i] - pLF[p];
          if (!p) { if (j === 1) v = lA(v, w); }
          else if (ln[p - 1] !== 2 && lF[po + p - 1] > NI * .5) v = lA(v, lF[po + p - 1] + pLE[p] - pLE[p - 1] + w);
        }
      }
      lF[ro + i] = v;
    }
  }
  if (lF[k * st + L] <= NI * .5) return -1;
  const ko = k * st;
  for (let i = 0; i <= L; i++) lB[ko + i] = pF[L] === pF[i] ? pLE[L] - pLE[i] : NI;
  for (let j = k - 1; j >= 0; j--) {
    const bl = cl[j], ro = j * st, no = ro + st; lB[ro + L] = NI;
    for (let i = L - 1; i >= 0; i--) {
      let v = NI;
      if (ln[i] !== 2 && lB[ro + i + 1] > NI * .5) v = lB[ro + i + 1] + pLE[i + 1] - pLE[i];
      if (i + bl <= L) {
        const e = i + bl;
        if (pE[e] === pE[i]) {
          const w = pLF[e] - pLF[i];
          if (e === L) { if (j === k - 1) v = lA(v, w); }
          else if (ln[e] !== 2 && lB[no + e + 1] > NI * .5) v = lA(v, w + pLE[e + 1] - pLE[e] + lB[no + e + 1]);
        }
      }
      lB[ro + i] = v;
    }
  }
  eA.fill(NI, 0, L); fA.fill(NI, 0, L);
  for (let j = 0; j <= k; j++) { const o = j * st; for (let i = 0; i < L; i++) if (ln[i] !== 2 && lF[o + i] > NI * .5 && lB[o + i + 1] > NI * .5) eA[i] = lA(eA[i], lF[o + i] + pLE[i + 1] - pLE[i] + lB[o + i + 1]); }
  for (let j = 0; j < k; j++) {
    const bl = cl[j], po = j * st, no = po + st;
    for (let p = 0; p + bl <= L; p++) {
      const e = p + bl; if (pE[e] !== pE[p]) continue;
      let lw = !p ? (!j ? 0 : NI) : ln[p - 1] !== 2 && lF[po + p - 1] > NI * .5 ? lF[po + p - 1] + pLE[p] - pLE[p - 1] : NI;
      if (lw <= NI * .5) continue;
      let rw = e === L ? (j === k - 1 ? 0 : NI) : ln[e] !== 2 && lB[no + e + 1] > NI * .5 ? pLE[e + 1] - pLE[e] + lB[no + e + 1] : NI;
      if (rw <= NI * .5) continue;
      const w = lw + pLF[e] - pLF[p] + rw;
      for (let t = p; t < e; t++) fA[t] = lA(fA[t], w);
    }
  }
  let c = 0;
  for (let i = 0; i < L; i++) {
    const hf = fA[i] > NI * .5, he = eA[i] > NI * .5; if (!hf && !he) return -1;
    if (hf && !he) { oP[i] = 1; if (!ln[i]) { oH[i] = 2; c++; } else oH[i] = ln[i]; }
    else if (!hf && he) { oP[i] = 0; if (!ln[i]) { oH[i] = 1; c++; } else oH[i] = ln[i]; }
    else { oP[i] = 1 / (1 + EX(eA[i] - fA[i])); oH[i] = ln[i]; }
  }
  return c;
}
function solve(w, h, rows, cols) {
  const n = w * h, g = new Uint8Array(n), rU = new Int32Array(h).fill(w), cU = new Int32Array(w).fill(h), tr = new Int32Array(n + 4);
  let tT = 0, rem = n;
  const iQ = new Uint8Array(h + w), q = new Int32Array(h + w + 4), cap = q.length, lS = new Uint8Array(ML), pS = new Float64Array(ML);
  const asg = (i, v) => { const r = (i / w) | 0; g[i] = v; rU[r]--; cU[i - r * w]--; rem--; tr[tT++] = i; };
  const und = (m) => { while (tT > m) { const i = tr[--tT], r = (i / w) | 0; g[i] = 0; rU[r]++; cU[i - r * w]++; rem++; } };
  function prop(init, lw) {
    let hd = 0, tl = 0; iQ.fill(0);
    if (!init) for (let i = 0; i < h + w; i++) { q[tl++] = i; iQ[i] = 1; }
    else for (let i = 0; i < init.length; i++) { const d = init[i]; if (!iQ[d]) { q[tl++] = d; iQ[d] = 1; } }
    while (hd !== tl) {
      const id = q[hd]; hd = (hd + 1) % cap; iQ[id] = 0;
      if (id < h) {
        const b = id * w; for (let c = 0; c < w; c++) lS[c] = g[b + c];
        const ch = hL(lS, w, rows[id]); if (ch < 0) { if (lw) lw[id]++; return 0; }
        if (ch) for (let c = 0; c < w; c++) if (!g[b + c] && oH[c]) { asg(b + c, oH[c]); if (!iQ[h + c]) { q[tl] = h + c; tl = (tl + 1) % cap; iQ[h + c] = 1; } }
      } else {
        const c = id - h; for (let r = 0; r < h; r++) lS[r] = g[r * w + c];
        const ch = hL(lS, h, cols[c]); if (ch < 0) { if (lw) lw[id]++; return 0; }
        if (ch) for (let r = 0; r < h; r++) { const x = r * w + c; if (!g[x] && oH[r]) { asg(x, oH[r]); if (!iQ[r]) { q[tl] = r; tl = (tl + 1) % cap; iQ[r] = 1; } } }
      }
    }
    return 1;
  }
  function bp(r2c, c2r, it, dm) {
    for (let t = 0; t < it && rem; t++) {
      const d1 = [];
      for (let r = 0; r < h; r++) {
        if (!rU[r]) continue; const b = r * w;
        for (let c = 0; c < w; c++) { lS[c] = g[b + c]; pS[c] = c2r[b + c]; }
        if (bL(lS, pS, w, rows[r]) < 0) return 0;
        for (let c = 0; c < w; c++) {
          const x = b + c; if (!g[x] && oH[c]) { asg(x, oH[c]); d1.push(h + c); }
          if (!g[x]) { const po = oP[c], pr = pS[c], nm = po * (1 - pr), dn = nm + (1 - po) * pr, cv = Math.max(.005, Math.min(.995, dn > 0 ? nm / dn : .5)); r2c[x] = dm * r2c[x] + (1 - dm) * cv; }
          else r2c[x] = g[x] === 2 ? .9999 : .0001;
        }
      }
      if (d1.length && !prop(d1, null)) return 0;
      const d2 = [];
      for (let c = 0; c < w; c++) {
        if (!cU[c]) continue;
        for (let r = 0; r < h; r++) { const x = r * w + c; lS[r] = g[x]; pS[r] = r2c[x]; }
        if (bL(lS, pS, h, cols[c]) < 0) return 0;
        for (let r = 0; r < h; r++) {
          const x = r * w + c; if (!g[x] && oH[r]) { asg(x, oH[r]); d2.push(r); }
          if (!g[x]) { const po = oP[r], pr = pS[r], nm = po * (1 - pr), dn = nm + (1 - po) * pr, cv = Math.max(.005, Math.min(.995, dn > 0 ? nm / dn : .5)); c2r[x] = dm * c2r[x] + (1 - dm) * cv; }
          else c2r[x] = g[x] === 2 ? .9999 : .0001;
        }
      }
      if (d2.length && !prop(d2, null)) return 0;
    }
    return 1;
  }
  const luby = (k) => { let m = 1; while ((1 << m) - 1 < k) m++; return k === (1 << m) - 1 ? 1 << (m - 1) : luby(k - (1 << (m - 1)) + 1); };
  function endDFS(r2c, c2r, add) {
    const lim = hW + add, bm = tT, lw = new Float64Array(h + w).fill(1); let cf = 0, cl = 0;
    function dfs(fl) {
      if (!rem) return 1; if (hW >= lim || cf >= cl) return 0;
      let bi = -1, bs = -1e18, bv = 2;
      for (let r = 0; r < h; r++) {
        const ru = rU[r]; if (!ru) continue; const rw = lw[r], b = r * w;
        for (let c = 0; c < w; c++) {
          const x = b + c; if (g[x]) continue;
          const cu = cU[c], a = r2c[x], d = c2r[x], pf = a * d, p = pf / (pf + (1 - a) * (1 - d)), cn = p >= .5 ? p : 1 - p;
          const sc = (rw / ru + lw[h + c] / cu) * 30 + cn * 10 - (ru < cu ? ru : cu) * 1.5;
          if (sc > bs) { bs = sc; bi = x; bv = p >= .5 ? 2 : 1; }
        }
      }
      if (bi < 0) return 0;
      const r = (bi / w) | 0, c = bi - r * w, v1 = fl ? 3 - bv : bv;
      for (const v of [v1, 3 - v1]) {
        const mk = tT; asg(bi, v);
        if (prop([r, h + c], lw)) { if (dfs(fl)) return 1; } else cf++;
        und(mk); if (hW >= lim || cf >= cl) return 0;
      }
      return 0;
    }
    for (let ri = 1; hW < lim; ri++) { cf = 0; cl = luby(ri) * 32; if (dfs(ri % 4 === 0)) return 1; und(bm); if (cf < cl && hW < lim) return 0; }
    return 0;
  }
  hW = bW = 0; if (!prop(null, null) || !rem) return g;
  let bG = g.slice(), bR = rem; const rM = tT, maxB = 95000;
  const sc = [[.65, 18, 3, .015, .98, 0], [.55, 22, 3, .008, .992, 1], [.75, 24, 4, .01, .985, 2], [.48, 16, 2, .006, .995, 3], [.68, 20, 3, .012, .99, 4]];
  for (let si = 0; si < sc.length && bW < maxB; si++) {
    und(rM); const [dm, iI, sI, bF, th, sd] = sc[si], r2c = new Float64Array(n).fill(.5), c2r = new Float64Array(n).fill(.5);
    if (!bp(r2c, c2r, iI, dm)) continue; if (!rem) return g;
    let ok = 1, mD = 0;
    for (let rd = 0; rd < 400 && rem && bW < maxB; rd++) {
      if (rem < bR) { bR = rem; bG = g.slice(); }
      if (rem <= 260 && !mD) { mD = 1; if (endDFS(r2c, c2r, 35000)) return g; }
      if (rem <= 60) { if (endDFS(r2c, c2r, 45000)) return g; ok = 0; break; }
      const cs = [];
      for (let i = 0; i < n; i++) { if (g[i]) continue; const a = r2c[i], b = c2r[i], pf = a * b, p = pf / (pf + (1 - a) * (1 - b)); cs.push([i, p >= .5 ? p : 1 - p, p >= .5 ? 2 : 1]); }
      cs.sort((x, y) => y[1] - x[1] || x[0] - y[0]);
      let tf = 1;
      if (cs.length && cs[0][1] >= th) tf = Math.max(1, Math.min(cs.length, (rem * bF) | 0));
      else if (sd && cs.length > 1) { const pk = (sd + rd) % Math.min(4, cs.length), t = cs[0]; cs[0] = cs[pk]; cs[pk] = t; if (sd >= 3 && !rd) cs[0][2] = 3 - cs[0][2]; }
      let fx = 0;
      for (let j = 0; j < cs.length && fx < tf && rem; j++) {
        const [i, cn, v] = cs[j]; if (j && cn < th) break; if (g[i]) continue;
        const r = (i / w) | 0, c = i - r * w, mk = tT; asg(i, v);
        if (prop([r, h + c], null)) fx++;
        else { und(mk); asg(i, 3 - v); if (!prop([r, h + c], null)) { ok = 0; break; } fx++; }
      }
      if (!ok || !rem) break;
      if (!bp(r2c, c2r, sI, dm)) { ok = 0; break; }
    }
    if (ok && !rem) return g;
  }
  return rem ? bG : g;
}
for (const id of readdirSync(ID).sort()) {
  const ls = readFileSync(join(ID, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [w, h] = ls[0].trim().split(/\s+/).map(Number);
  const pc = (l) => { const t = l.trim(); return !t || t === '0' ? new Int32Array(0) : Int32Array.from(t.split(/\s+/).map(Number)); };
  const s = solve(w, h, ls.slice(1, 1 + h).map(pc), ls.slice(1 + h, 1 + h + w).map(pc)), out = [];
  for (let r = 0; r < h; r++) { let t = ''; for (let c = 0; c < w; c++) t += s[r * w + c] === 2 ? '#' : '.'; out.push(t); }
  mkdirSync(join(OD, id), { recursive: true });
  writeFileSync(join(OD, id, 'solution.txt'), out.join('\n') + '\n');
}
