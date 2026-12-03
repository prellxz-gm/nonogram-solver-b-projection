// Iterative-projection / divide-and-conquer nonogram solver (builder B).
// Two replicas (row lines / column lines) are projected exactly onto their
// clues in Gauss-Seidel sweeps; when the sweeps stall, probing rules out
// values cell by cell, and the search splits on the line with the fewest
// consistent placements (divide and conquer). Placement order is weighted
// by the clue-derived fill prior of the perpendicular lines (flip-weight).
// All budgets are deterministic work counts (nodes / trials), never the
// wall clock. No Date / Math.random anywhere.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

// ---------- parsing ----------
function parse(text) {
  const ls = text.trim().split('\n');
  const [W, H] = ls[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: ls.slice(1, 1 + H).map(clue), cols: ls.slice(1 + H, 1 + H + W).map(clue) };
}

// ---------- reusable scratch (single-threaded, sequential use only) ----------
const SCR = { prefE: new Int32Array(128), prefF: new Int32Array(128), fwd: new Uint8Array(8192), bwd: new Uint8Array(8192), canE: new Uint8Array(128), cover: new Int32Array(128), cnt: new Float64Array(8192) };
function pref(line) {
  const L = line.length;
  if (SCR.prefE.length < L + 1) { SCR.prefE = new Int32Array(L + 1); SCR.prefF = new Int32Array(L + 1); }
  const pe = SCR.prefE, pf = SCR.prefF;
  pe[0] = 0; pf[0] = 0;
  for (let i = 0; i < L; i++) { pe[i + 1] = pe[i] + (line[i] === E ? 1 : 0); pf[i + 1] = pf[i] + (line[i] === F ? 1 : 0); }
  return { pe, pf };
}

// ---------- exact line projection (forward/backward DP, fresh code) ----------
// Writes into out the cells every placement of clue consistent with line
// agrees on (F / E / U). Returns false on contradiction.
function projectLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const { pe, pf } = pref(line);
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const W1 = L + 1;
  const fwd = SCR.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    fwd[base] = 0; // no blocks fit in zero cells (stale scratch guard)
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1);
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = SCR.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, next = (j + 1) * W2;
    bwd[base + L] = 0; // blocks remain, empty suffix (stale scratch guard)
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== F && bwd[next + e + 1] === 1);
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canE = SCR.canE;
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  const cover = SCR.cover;
  for (let c = 0; c <= L; c++) cover[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      cover[s]++; cover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Gauss-Seidel sweeps over dirty lines only. seedR/seedC (Uint8 flags) give
// the initially dirty lines; null means all lines dirty. Returns
// 'solved' | 'stuck' | 'contradiction' | 'budget'.
function propagate(p, g, budget, seedR, seedC) {
  const { W, H, rows, cols } = p;
  const rD = seedR ? seedR.slice() : new Uint8Array(H).fill(1);
  const cD = seedC ? seedC.slice() : new Uint8Array(W).fill(1);
  const rb = new Int8Array(W), ro = new Int8Array(W), cb = new Int8Array(H), co = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rb[x] = g[y * W + x]; if (rb[x] === U) unk++; }
      if (!unk) continue;
      if (++work > budget.work) return { status: 'budget', work };
      if (!projectLine(rb, rows[y], ro)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) if (ro[x] !== rb[x]) { g[y * W + x] = ro[x]; cD[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cb[y] = g[y * W + x]; if (cb[y] === U) unk++; }
      if (!unk) continue;
      if (++work > budget.work) return { status: 'budget', work };
      if (!projectLine(cb, cols[x], co)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) if (co[y] !== cb[y]) { g[y * W + x] = co[y]; rD[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return { status: 'stuck', work };
  // No unknowns left: a full line is skipped by the loop above, so its
  // clue is never checked there — verify the whole grid explicitly
  // (a full grid that breaks a clue is a contradiction, not a solution).
  return { status: verifyGrid(p, g) ? 'solved' : 'contradiction', work };
}

// Whether a full grid satisfies every clue.
function verifyGrid(p, g) {
  const { W, H, rows, cols } = p;
  const clueOf = (cells) => {
    const o = [];
    let r = 0;
    for (const c of cells) { if (c === F) r++; else if (r > 0) { o.push(r); r = 0; } }
    if (r > 0) o.push(r);
    return o;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const row = [];
    for (let x = 0; x < W; x++) row.push(g[y * W + x]);
    if (!same(clueOf(row), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(g[y * W + x]);
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// ---------- placement counting / enumeration for one line ----------
// Number of placements consistent with line, capped at cap+1.
function countPlacements(line, clue, cap) {
  const L = line.length, k = clue.length;
  const { pe, pf } = pref(line);
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const W1 = L + 1;
  const cnt = SCR.cnt;
  for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    cnt[base] = 0; // stale scratch guard
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== F ? cnt[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        v += j === 1 ? cnt[s] : (s >= 1 && line[s - 1] !== F ? cnt[prev + s - 1] : 0);
      }
      cnt[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[k * W1 + L];
}

// All placements (as Int8Array lines) up to cap, in deterministic order.
function enumPlacements(line, clue, cap) {
  const L = line.length, k = clue.length;
  const { pe, pf } = pref(line);
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const rem = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) rem[j] = rem[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const out = [];
  const cur = new Int8Array(L).fill(E);
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    // the separator cell before pos (pos-1) must be empty, not forced filled
    if (j > 0 && line[pos - 1] === F) return;
    if (j === k) {
      // pos may be L+1 when the last block ends exactly at the line's end
      if (pos > L || noF(pos, L)) out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + rem[j] <= L; s++) {
      if (out.length >= cap) return;
      if (!noF(pos, s) || !noE(s, s + len)) continue;
      for (let t = s; t < s + len; t++) cur[t] = F;
      rec(j + 1, s + len + 1);
      for (let t = s; t < s + len; t++) cur[t] = E;
      if (line[s] === F) break; // a filled cell must be covered by this block
    }
  };
  rec(0, 0);
  return out;
}

// ---------- exact weighted line marginals (belief propagation) ----------
// For one line: the probability each cell is filled, over all placements of
// clue consistent with mask, weighted by the incoming per-cell beliefs wIn
// (from the perpendicular replica). Returns false when no placement fits.
// Uses float forward/backward DP with per-row normalisation; log-true
// values are recovered from the row scales for the marginal ratios.
function lineMarginals(mask, clue, wIn, out) {
  const L = mask.length, k = clue.length;
  const { pe, pf } = pref(mask);
  const noE = (a, b) => pe[b] - pe[a] === 0;
  const noF = (a, b) => pf[b] - pf[a] === 0;
  const lw = new Float64Array(L + 1), l1 = new Float64Array(L + 1);
  const NEGLOG = -10000; // log-zero sentinel: exp() underflows to 0, yet
  // prefix-log differences keep full float64 precision (unlike -1e18)
  for (let i = 0; i < L; i++) {
    const w = mask[i] === F ? 1 : mask[i] === E ? 0 : wIn[i] < 1e-6 ? 1e-6 : wIn[i] > 1 - 1e-6 ? 1 - 1e-6 : wIn[i];
    lw[i + 1] = lw[i] + (w >= 1 ? 0 : w <= 0 ? NEGLOG : Math.log(w));
    l1[i + 1] = l1[i] + (w >= 1 ? NEGLOG : w <= 0 ? 0 : Math.log(1 - w));
  }
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  const fScale = new Float64Array(k + 1); // log of cumulative row scale
  const segW = (s, e) => { const d = lw[e] - lw[s]; return d < -700 ? 0 : Math.exp(d); };
  // row 0: all-empty prefix weights
  let mx = 0;
  for (let i = 0; i <= L; i++) { const d = l1[i] - l1[0]; fwd[i] = d < -700 ? 0 : Math.exp(d); if (fwd[i] > mx) mx = fwd[i]; }
  fScale[0] = mx > 0 ? Math.log(mx) : 0;
  if (mx > 0) for (let i = 0; i <= L; i++) fwd[i] /= mx;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, prev = (j - 1) * W1;
    mx = 0;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && mask[i - 1] !== F) {
        const w1 = mask[i - 1] === E ? 1 : 1 - (wIn[i - 1] < 1e-6 ? 1e-6 : wIn[i - 1] > 1 - 1e-6 ? 1 - 1e-6 : wIn[i - 1]);
        v += fwd[base + i - 1] * w1;
      }
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        let bv = 0;
        if (j === 1) bv = noF(0, s) ? fwd[s] : 0;
        else if (s >= 1 && mask[s - 1] !== F) {
          bv = fwd[prev + s - 1];
          // the separator cell s-1 is empty: its (1-w) factor belongs here
          if (bv > 0) bv *= mask[s - 1] === E ? 1 : 1 - (wIn[s - 1] < 1e-6 ? 1e-6 : wIn[s - 1] > 1 - 1e-6 ? 1 - 1e-6 : wIn[s - 1]);
        }
        if (bv > 0) v += bv * segW(s, i);
      }
      fwd[base + i] = v;
      if (v > mx) mx = v;
    }
    fScale[j] = fScale[j - 1] + (mx > 0 ? Math.log(mx) : 0);
    if (mx > 0) for (let i = 0; i <= L; i++) fwd[base + i] /= mx;
  }
  const logZ = fScale[k] + (fwd[k * W1 + L] > 0 ? Math.log(fwd[k * W1 + L]) : NEGLOG);
  if (logZ <= NEGLOG / 2) return false;
  // backward DP
  const bwd = new Float64Array((k + 1) * W1);
  const bScale = new Float64Array(k + 1);
  mx = 0;
  for (let i = 0; i <= L; i++) { const d = l1[L] - l1[i]; bwd[k * W1 + i] = d < -700 ? 0 : Math.exp(d); if (bwd[k * W1 + i] > mx) mx = bwd[k * W1 + i]; }
  bScale[k] = mx > 0 ? Math.log(mx) : 0;
  if (mx > 0) for (let i = 0; i <= L; i++) bwd[k * W1 + i] /= mx;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W1, next = (j + 1) * W1;
    mx = 0;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && mask[i] !== F) {
        const w1 = mask[i] === E ? 1 : 1 - (wIn[i] < 1e-6 ? 1e-6 : wIn[i] > 1 - 1e-6 ? 1 - 1e-6 : wIn[i]);
        v += bwd[base + i + 1] * w1;
      }
      const e = i + len;
      if (e <= L && noE(i, e)) {
        let bv = 0;
        if (j === k - 1) bv = bwd[k * W1 + e];
        else if (e < L && mask[e] !== F) {
          bv = bwd[next + e + 1];
          // the separator cell e is empty: its (1-w) factor belongs here
          if (bv > 0) bv *= mask[e] === E ? 1 : 1 - (wIn[e] < 1e-6 ? 1e-6 : wIn[e] > 1 - 1e-6 ? 1 - 1e-6 : wIn[e]);
        }
        if (bv > 0) v += bv * segW(i, e);
      }
      bwd[base + i] = v;
      if (v > mx) mx = v;
    }
    bScale[j] = bScale[j + 1] + (mx > 0 ? Math.log(mx) : 0);
    if (mx > 0) for (let i = 0; i <= L; i++) bwd[base + i] /= mx;
  }
  const logFwd = (j, i) => (fwd[j * W1 + i] > 0 ? Math.log(fwd[j * W1 + i]) : NEGLOG) + fScale[j];
  const logBwd = (j, i) => (bwd[j * W1 + i] > 0 ? Math.log(bwd[j * W1 + i]) : NEGLOG) + bScale[j];
  const diff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j], e0 = len;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (!noE(s, e)) continue;
      let lf, lb;
      if (j === 0) { if (!noF(0, s)) continue; lf = logFwd(0, s); }
      else { if (s < 1 || mask[s - 1] === F) continue; lf = logFwd(j, s - 1); }
      if (j === k - 1) lb = logBwd(k, e);
      else { if (e >= L || mask[e] === F) continue; lb = logBwd(j + 1, e + 1); }
      if (lf <= NEGLOG / 2 || lb <= NEGLOG / 2) continue;
      const d = lw[e] - lw[s];
      if (d < -700) continue;
      // separator cells (s-1 before, e after) are empty: their (1-w)
      // factors are in neither the fwd nor the bwd part
      let sep = 0;
      if (j > 0) sep += mask[s - 1] === E ? 0 : Math.log(1 - (wIn[s - 1] < 1e-6 ? 1e-6 : wIn[s - 1] > 1 - 1e-6 ? 1 - 1e-6 : wIn[s - 1]));
      if (j < k - 1) sep += mask[e] === E ? 0 : Math.log(1 - (wIn[e] < 1e-6 ? 1e-6 : wIn[e] > 1 - 1e-6 ? 1 - 1e-6 : wIn[e]));
      const lv = lf + d + sep + lb - logZ;
      if (lv < -700) continue;
      const v = Math.exp(lv);
      diff[s] += v; diff[e] -= v;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    out[c] = run < 0 ? 0 : run > 1 ? 1 : run;
  }
  return true;
}

// ---------- belief propagation (two replicas, exact line marginals) ----------
// rB: row replica beliefs, cB: column replica beliefs; each sweep updates
// each replica from the other's marginals. Cells both replicas are sure
// about become hard facts and are re-propagated exactly. Deterministic:
// fixed iteration count, fixed order, no clock.
function beliefPropagate(p, mask0, budget, maxSweeps) {
  const { W, H, rows, cols } = p;
  const N = W * H;
  const mask = mask0.slice();
  const rB = new Float64Array(N), cB = new Float64Array(N);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    const pr = (rows[y].reduce((a, b) => a + b, 0) / W + cols[x].reduce((a, b) => a + b, 0) / H) / 2;
    const v = mask[i] === F ? 1 : mask[i] === E ? 0 : pr < 0.02 ? 0.02 : pr > 0.98 ? 0.98 : pr;
    rB[i] = v; cB[i] = v;
  }
  const maskLine = new Int8Array(Math.max(W, H));
  const wLine = new Float64Array(Math.max(W, H));
  const outLine = new Float64Array(Math.max(W, H));
  let guide = new Float64Array(N);
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let delta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { maskLine[x] = mask[y * W + x]; wLine[x] = cB[y * W + x]; }
      if (!lineMarginals(maskLine.subarray(0, W), rows[y], wLine.subarray(0, W), outLine.subarray(0, W))) return null;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (mask[i] !== U) continue;
        const nv = 0.5 * rB[i] + 0.5 * outLine[x];
        const d = nv > rB[i] ? nv - rB[i] : rB[i] - nv;
        if (d > delta) delta = d;
        rB[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { maskLine[y] = mask[y * W + x]; wLine[y] = rB[y * W + x]; }
      if (!lineMarginals(maskLine.subarray(0, H), cols[x], wLine.subarray(0, H), outLine.subarray(0, H))) return null;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (mask[i] !== U) continue;
        const nv = 0.5 * cB[i] + 0.5 * outLine[y];
        const d = nv > cB[i] ? nv - cB[i] : cB[i] - nv;
        if (d > delta) delta = d;
        cB[i] = nv;
      }
    }
    guide = new Float64Array(N);
    for (let i = 0; i < N; i++) guide[i] = (rB[i] + cB[i]) / 2;
    if (delta < 0.001) break;
  }
  // Candidates for probe-verification: cells both replicas are sure about.
  // They are NOT facts yet — the caller probes each one and only keeps it
  // when the opposite value contradicts (a wrong BP cell must never poison
  // the grid).
  const cand = [];
  for (let i = 0; i < N; i++) if (mask[i] === U) cand.push(i);
  cand.sort((a, b) => Math.abs(guide[b] - 0.5) - Math.abs(guide[a] - 0.5));
  return { grid: mask, solved: false, guide, cand };
}

// ---------- beam search over line placements ----------
// States are propagated grids. Each step expands every beam state on its
// most constrained line (fewest unknowns), trying that line's placements
// (best-first by BP guide + clue prior), propagating each child and keeping
// the beamWidth states with the fewest unknowns (propagation cascade) and
// the least disagreement with the guide. Deterministic: fixed beam width,
// fixed ordering, work-count budget (child propagations).
function beamSolve(p, g0, guide, budget, beamWidth, maxChildren) {
  const { W, H, rows, cols } = p;
  const N = W * H;
  const rowPrior = p.rows.map((c) => c.reduce((a, b) => a + b, 0) / W);
  const colPrior = p.cols.map((c) => c.reduce((a, b) => a + b, 0) / H);
  const unknowns = (g) => { let n = 0; for (let i = 0; i < N; i++) if (g[i] === U) n++; return n; };
  const disagree = (g) => {
    if (!guide) return 0;
    let d = 0;
    for (let i = 0; i < N; i++) if (g[i] !== U && (g[i] === F ? 1 : 0) !== (guide[i] >= 0.5 ? 1 : 0)) d++;
    return d;
  };
  const lineCells = (isRow, idx, g) => {
    const L = isRow ? W : H, a = new Int8Array(L);
    for (let i = 0; i < L; i++) a[i] = isRow ? g[idx * W + i] : g[i * W + idx];
    return a;
  };
  const setLine = (isRow, idx, g, pl) => {
    for (let i = 0; i < pl.length; i++) g[isRow ? idx * W + i : i * W + idx] = pl[i];
  };
  const hashGrid = (g) => { let h = 2166136261; for (let i = 0; i < g.length; i++) { h ^= g[i] + 1; h = Math.imul(h, 16777619); } return h >>> 0; };
  let states = [{ g: g0.slice(), unk: unknowns(g0), dis: disagree(g0) }];
  let children = 0;
  for (let step = 0; step < 300 && children < maxChildren; step++) {
    const next = [];
    const seen = new Set();
    for (const st of states) {
      if (st.unk === 0) return { grid: st.g, solved: true };
      // most constrained line (fewest unknowns, cap 24)
      let bestLine = null, fewest = Infinity;
      for (let y = 0; y < H; y++) {
        let unk = 0;
        for (let x = 0; x < W; x++) if (st.g[y * W + x] === U) unk++;
        if (unk > 0 && unk < fewest) { fewest = unk; bestLine = { isRow: true, idx: y }; }
      }
      for (let x = 0; x < W; x++) {
        let unk = 0;
        for (let y = 0; y < H; y++) if (st.g[y * W + x] === U) unk++;
        if (unk > 0 && unk < fewest) { fewest = unk; bestLine = { isRow: false, idx: x }; }
      }
      if (!bestLine) continue;
      const { isRow, idx } = bestLine;
      const line = lineCells(isRow, idx, st.g);
      // Few unknowns: enumerate placements. Many unknowns (or too many
      // placements): single-cell branch on this line's first unknown.
      const pls = fewest <= 24 ? enumPlacements(line, isRow ? rows[idx] : cols[idx], 65) : [];
      if (pls.length === 0 || pls.length >= 65) {
        // single-cell branch on this line's first unknown
        let cell = -1;
        for (let i = 0; i < line.length; i++) if (line[i] === U) { cell = isRow ? idx * W + i : i * W + idx; break; }
        if (cell < 0) continue;
        const order = guide && guide[cell] >= 0.5 ? [F, E] : [E, F];
        for (const v of order) {
          const t = st.g.slice(); t[cell] = v;
          const y = (cell / W) | 0, x = cell % W;
          const sR = new Uint8Array(H), sC = new Uint8Array(W);
          sR[y] = 1; sC[x] = 1;
          children++;
          const r = propagate(p, t, budget, sR, sC);
          if (r.status === 'contradiction') continue;
          if (r.status === 'solved') return { grid: t, solved: true };
          const key = hashGrid(t);
          if (seen.has(key)) continue;
          seen.add(key);
          next.push({ g: t, unk: unknowns(t), dis: disagree(t) });
        }
        continue;
      }
      const scored = pls.map((pl) => {
        let s = 0;
        for (let i = 0; i < pl.length; i++) {
          const pr = isRow ? colPrior[i] : rowPrior[i];
          const q = pl[i] === F ? pr : 1 - pr;
          s += q > 0.001 ? Math.log(q) : -7;
          if (guide) {
            const gi = guide[isRow ? idx * W + i : i * W + idx];
            s += pl[i] === F ? (gi - 0.5) * 4 : (0.5 - gi) * 4;
          }
        }
        return { pl, s };
      });
      scored.sort((a, b) => b.s - a.s);
      for (const { pl } of scored.slice(0, 12)) {
        const t = st.g.slice(); setLine(isRow, idx, t, pl);
        const sR = new Uint8Array(H), sC = new Uint8Array(W);
        if (isRow) for (let x = 0; x < W; x++) sC[x] = 1; else for (let y = 0; y < H; y++) sR[y] = 1;
        children++;
        if (children > maxChildren) break;
        const r = propagate(p, t, budget, sR, sC);
        if (r.status === 'contradiction') continue;
        if (r.status === 'solved') return { grid: t, solved: true };
        const key = hashGrid(t);
        if (seen.has(key)) continue;
        seen.add(key);
        next.push({ g: t, unk: unknowns(t), dis: disagree(t) });
      }
    }
    if (next.length === 0) return null;
    next.sort((a, b) => (a.unk - b.unk) || (a.dis - b.dis));
    states = next.slice(0, beamWidth);
    if (states[0].unk === 0) return { grid: states[0].g, solved: true };
  }
  // best remaining state as a seed (fewest unknowns)
  states.sort((a, b) => (a.unk - b.unk) || (a.dis - b.dis));
  return { grid: states[0].g, solved: false };
}

// ---------- solver ----------
function solvePuzzle(p) {
  const { W, H } = p;
  const N = W * H;
  const rowPrior = p.rows.map((c) => c.reduce((a, b) => a + b, 0) / W);
  const colPrior = p.cols.map((c) => c.reduce((a, b) => a + b, 0) / H);
  const nodeBudget = N <= 900 ? 20000 : N <= 2500 ? 3000 : 300;
  const trialBudget = N <= 900 ? 6000 : N <= 2500 ? 4000 : 1800;
  const budget = { work: 1000000 };
  let nodes = 0, trials = 0, aborted = false;
  let best = null, bestUnk = Infinity;
  let solution = null;

  const unknowns = (g) => { let n = 0; for (let i = 0; i < N; i++) if (g[i] === U) n++; return n; };
  const noteBest = (g) => {
    const u = unknowns(g);
    if (u < bestUnk) { bestUnk = u; best = g.slice(); }
  };
  const lineCells = (isRow, idx, g) => {
    const L = isRow ? W : H, a = new Int8Array(L);
    for (let i = 0; i < L; i++) a[i] = isRow ? g[idx * W + i] : g[i * W + idx];
    return a;
  };
  const setLine = (isRow, idx, g, pl) => {
    for (let i = 0; i < pl.length; i++) g[isRow ? idx * W + i : i * W + idx] = pl[i];
  };

  // Bounded probing: try both values on cells of the most constrained
  // lines; a contradicting value is ruled out. Returns
  // 'solved' | 'contradiction' | 'moved' | 'stuck'.
  // maxUnk: only lines with at most this many unknowns supply cells.
  const probePass = (g, maxUnk = 40, maxCells = 300) => {
    // candidate lines, most constrained first
    const lines = [];
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === U) unk++;
      if (unk > 0 && unk <= maxUnk) lines.push({ isRow: true, idx: y, unk });
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === U) unk++;
      if (unk > 0 && unk <= maxUnk) lines.push({ isRow: false, idx: x, unk });
    }
    lines.sort((a, b) => a.unk - b.unk);
    const cells = [];
    const seen = new Uint8Array(N);
    for (const ln of lines) {
      const L = ln.isRow ? W : H;
      for (let i = 0; i < L; i++) {
        const cell = ln.isRow ? ln.idx * W + i : i * W + ln.idx;
        if (g[cell] === U && !seen[cell]) { seen[cell] = 1; cells.push(cell); }
      }
      if (cells.length >= maxCells) break;
    }
    return probeCells(g, cells);
  };

  // Probe exactly the given cells (both values, seeded propagation).
  const probeCells = (g, cells) => {
    let moved = false;
    for (const cell of cells) {
      if (trials >= trialBudget || aborted) break;
      if (g[cell] !== U) continue;
      const y = (cell / W) | 0, x = cell % W;
      const sR = new Uint8Array(H), sC = new Uint8Array(W);
      sR[y] = 1; sC[x] = 1;
      let badF = false, badE = false, solvedGrid = null;
      for (const v of [F, E]) {
        trials++;
        const t = g.slice(); t[cell] = v;
        const r = propagate(p, t, budget, sR, sC);
        if (r.status === 'contradiction') { if (v === F) badF = true; else badE = true; }
        else if (r.status === 'solved') { solvedGrid = t; break; }
      }
      if (solvedGrid) { g.set(solvedGrid); return 'solved'; }
      if (badF && !badE) { g[cell] = E; moved = true; }
      else if (badE && !badF) { g[cell] = F; moved = true; }
      else if (badF && badE) return 'contradiction';
    }
    if (moved) {
      const r = propagate(p, g, budget);
      if (r.status === 'solved') return 'solved';
      if (r.status === 'contradiction') return 'contradiction';
    }
    return moved ? 'moved' : 'stuck';
  };

  const dfs = (g, seedR, seedC) => {
    if (solution || aborted) return;
    if (++nodes > nodeBudget) { aborted = true; return; }
    const r = propagate(p, g, budget, seedR, seedC);
    if (r.status === 'contradiction' || r.status === 'budget') return;
    if (r.status === 'solved') { solution = g.slice(); return; }
    noteBest(g);
    // Divide: pick the line with the fewest consistent placements.
    let bestLine = null;
    let fewestUnk = Infinity, fewestLine = null;
    const scan = (isRow, idx) => {
      if (bestLine && bestLine.count === 2) return;
      const line = lineCells(isRow, idx, g);
      let unk = 0;
      for (let i = 0; i < line.length; i++) if (line[i] === U) unk++;
      if (!unk) return;
      if (unk < fewestUnk) { fewestUnk = unk; fewestLine = { isRow, idx }; }
      if (unk > 20) return;
      const c = countPlacements(line, isRow ? p.rows[idx] : p.cols[idx], 64);
      if (c > 1 && (!bestLine || c < bestLine.count)) bestLine = { isRow, idx, count: c, unk };
    };
    for (let y = 0; y < H; y++) scan(true, y);
    for (let x = 0; x < W; x++) scan(false, x);
    if (bestLine && bestLine.count <= 64) {
      const { isRow, idx } = bestLine;
      // Probe the branch line's own cells first: a forced cell collapses
      // the placement set before any branching happens.
      if (bestLine.count > 4 && trials < trialBudget) {
        const line0 = lineCells(isRow, idx, g);
        const cells0 = [];
        for (let i = 0; i < line0.length; i++) if (line0[i] === U) cells0.push(isRow ? idx * W + i : i * W + idx);
        const pr0 = probeCells(g, cells0);
        if (pr0 === 'solved') { solution = g.slice(); return; }
        if (pr0 === 'contradiction') return;
        if (pr0 === 'moved') { dfs(g, null, null); return; }
      }
      const line = lineCells(isRow, idx, g);
      const pls = enumPlacements(line, isRow ? p.rows[idx] : p.cols[idx], 64);
      const scored = pls.map((pl) => {
        let s = 0;
        for (let i = 0; i < pl.length; i++) {
          const pr = isRow ? colPrior[i] : rowPrior[i];
          const q = pl[i] === F ? pr : 1 - pr;
          s += q > 0.001 ? Math.log(q) : -7;
          if (guide) {
            const gi = guide[isRow ? idx * W + i : i * W + idx];
            s += pl[i] === F ? (gi - 0.5) * 4 : (0.5 - gi) * 4;
          }
        }
        return { pl, s };
      });
      scored.sort((a, b) => b.s - a.s);
      for (const { pl } of scored) {
        const t = g.slice(); setLine(isRow, idx, t, pl);
        // the set line is complete; only the perpendicular lines are dirty
        const sR = new Uint8Array(H), sC = new Uint8Array(W);
        if (isRow) for (let x = 0; x < W; x++) sC[x] = 1; else for (let y = 0; y < H; y++) sR[y] = 1;
        dfs(t, sR, sC);
        if (solution || aborted) return;
      }
      return;
    }
    // No small-placement line: probe once, then single-cell branch.
    if (trials < trialBudget) {
      const pr = probePass(g);
      if (pr === 'solved') { solution = g.slice(); return; }
      if (pr === 'contradiction') return;
      if (pr === 'moved') { dfs(g, null, null); return; }
    }
    if (!fewestLine) return;
    const { isRow, idx } = fewestLine;
    const line = lineCells(isRow, idx, g);
    let cell = -1;
    for (let i = 0; i < line.length; i++) if (line[i] === U) { cell = isRow ? idx * W + i : i * W + idx; break; }
    if (cell < 0) return;
    // Probe this cell first: if one value contradicts, it is forced and
    // no branch is needed.
    if (trials < trialBudget) {
      const pr = probeCells(g, [cell]);
      if (pr === 'solved') { solution = g.slice(); return; }
      if (pr === 'contradiction') return;
      if (pr === 'moved') { dfs(g, null, null); return; }
    }
    const y = (cell / W) | 0, x = cell % W;
    const pr = guide ? guide[cell] : (rowPrior[y] + colPrior[x]) / 2;
    const order = pr >= 0.5 ? [F, E] : [E, F];
    for (const v of order) {
      const t = g.slice(); t[cell] = v;
      const sR = new Uint8Array(H), sC = new Uint8Array(W);
      sR[y] = 1; sC[x] = 1;
      dfs(t, sR, sC);
      if (solution || aborted) return;
    }
  };

  const g0 = new Int8Array(N);
  const r0 = propagate(p, g0, budget, null, null);
  if (r0.status === 'solved') return { grid: g0, solved: true, nodes, trials };
  let g = g0;
  for (let round = 0; round < 3 && trials < trialBudget; round++) {
    const pr = probePass(g);
    if (pr === 'solved') return { grid: g, solved: true, nodes, trials };
    if (pr === 'contradiction' || pr === 'stuck') break;
  }
  // Belief propagation (two rounds): exact line marginals in two replicas.
  // BP never hard-sets by itself — its confident cells are probe-verified
  // (only a value whose opposite contradicts becomes a fact), then a
  // second BP round sharpens beliefs on the verified grid. The shared
  // belief guides the search order.
  let guide = null;
  const bpSweeps = N <= 900 ? 50 : N <= 2500 ? 20 : 12;
  for (let bpRound = 0; bpRound < 2; bpRound++) {
    const bp = beliefPropagate(p, g, budget, bpSweeps);
    if (!bp) break;
    guide = bp.guide;
    const cand = bp.cand.filter((i) => bp.guide[i] > 0.99 || bp.guide[i] < 0.01).slice(0, 400);
    if (cand.length === 0 || trials >= trialBudget) break;
    const snap = g.slice();
    const pr = probeCells(g, cand);
    if (pr === 'solved') return { grid: g, solved: true, nodes, trials };
    if (pr === 'contradiction') { g = snap; break; }
    const r = propagate(p, g, budget);
    if (r.status === 'solved') return { grid: g, solved: true, nodes, trials };
    if (r.status === 'contradiction') { g = snap; break; }
  }
  for (let round = 0; round < 3 && trials < trialBudget; round++) {
    const pr = probePass(g);
    if (pr === 'solved') return { grid: g, solved: true, nodes, trials };
    if (pr === 'contradiction' || pr === 'stuck') break;
  }
  // Beam search over line placements, seeded by the BP grid and guide.
  // Only a solved beam is adopted: an unsolved beam seed holds branch
  // choices, not facts, and must not poison the DFS base grid.
  if (N > 900) {
    const beam = beamSolve(p, g, guide, budget, 8, N <= 2500 ? 1500 : 800);
    if (beam && beam.solved) return { grid: beam.grid, solved: true, nodes, trials };
  }
  dfs(g, null, null);
  if (solution) return { grid: solution, solved: true, nodes, trials };
  const out = best ? best.slice() : g;
  for (let i = 0; i < N; i++) {
    if (out[i] === U) {
      const y = (i / W) | 0, x = i % W;
      const pr = guide ? guide[i] : (rowPrior[y] + colPrior[x]) / 2;
      out[i] = pr > 0.5 ? F : E;
    }
  }
  return { grid: out, solved: false, nodes, trials, aborted };
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const res = solvePuzzle(p);
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += res.grid[y * p.W + x] === F ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
