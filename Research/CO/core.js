/* Numerical core: entropic optimal transport on tensor grids (log-domain, separable kernels),
   Brenier potential, energy-conservation check, and ray tracing with the law of reflection. */
(function (G) {
  const N1 = 96, N2 = 64, M1 = 120, M2 = 60;
  const S = { x0: -1, x1: 1, y0: -2 / 3, y1: 2 / 3 };
  const T = { x0: -1.5, x1: 1.5, y0: -0.75, y1: 0.75 };
  const hs1 = (S.x1 - S.x0) / N1, hs2 = (S.y1 - S.y0) / N2;
  const ht1 = (T.x1 - T.x0) / M1, ht2 = (T.y1 - T.y0) / M2;
  const xs1 = Float64Array.from({ length: N1 }, (_, i) => S.x0 + (i + 0.5) * hs1);
  const xs2 = Float64Array.from({ length: N2 }, (_, i) => S.y0 + (i + 0.5) * hs2);
  const yt1 = Float64Array.from({ length: M1 }, (_, j) => T.x0 + (j + 0.5) * ht1);
  const yt2 = Float64Array.from({ length: M2 }, (_, j) => T.y0 + (j + 0.5) * ht2);

  function kern(a, b, eps) { // K[ia*nb+ib] = exp(-(a-b)^2/(2 eps))
    const K = new Float64Array(a.length * b.length);
    for (let i = 0; i < a.length; i++) for (let j = 0; j < b.length; j++) {
      const d = a[i] - b[j]; K[i * b.length + j] = Math.exp(-d * d / (2 * eps));
    }
    return K;
  }

  // log sum_a exp(pot_a/eps + logw_a) K(b,a), separable, stabilised per row.
  function lse(pot, logw, A1, A2, B1, B2, KB2A2, KB1A1, eps) {
    const Tm = new Float64Array(A1 * B2), tmp = new Float64Array(A2), w = new Float64Array(A2);
    for (let a1 = 0; a1 < A1; a1++) {
      let m = -Infinity;
      for (let a2 = 0; a2 < A2; a2++) { const v = pot[a1 * A2 + a2] / eps + logw[a1 * A2 + a2]; tmp[a2] = v; if (v > m) m = v; }
      if (m === -Infinity) { for (let b2 = 0; b2 < B2; b2++) Tm[a1 * B2 + b2] = -Infinity; continue; }
      for (let a2 = 0; a2 < A2; a2++) w[a2] = Math.exp(tmp[a2] - m);
      for (let b2 = 0; b2 < B2; b2++) {
        let s = 0; const r = b2 * A2;
        for (let a2 = 0; a2 < A2; a2++) s += KB2A2[r + a2] * w[a2];
        Tm[a1 * B2 + b2] = m + Math.log(s > 1e-300 ? s : 1e-300);
      }
    }
    const out = new Float64Array(B1 * B2), w1 = new Float64Array(A1);
    for (let b2 = 0; b2 < B2; b2++) {
      let m = -Infinity;
      for (let a1 = 0; a1 < A1; a1++) { const v = Tm[a1 * B2 + b2]; if (v > m) m = v; }
      for (let a1 = 0; a1 < A1; a1++) w1[a1] = Math.exp(Tm[a1 * B2 + b2] - m);
      for (let b1 = 0; b1 < B1; b1++) {
        let s = 0; const r = b1 * A1;
        for (let a1 = 0; a1 < A1; a1++) s += KB1A1[r + a1] * w1[a1];
        out[b1 * B2 + b2] = m + Math.log(s > 1e-300 ? s : 1e-300);
      }
    }
    return out;
  }

  const SCHED = [[0.05, 40], [0.02, 60], [0.008, 90], [0.004, 120], [0.002, 160], [0.0012, 220]];

  function Solver(f, g) { // f: N1*N2 (>=0), g: M1*M2 (>=0), any scale
    const sf = f.reduce((a, b) => a + b, 0), sg = g.reduce((a, b) => a + b, 0);
    this.mu = f.map(v => v / sf); this.nu = g.map(v => v / sg);
    this.lmu = this.mu.map(Math.log); this.lnu = this.nu.map(Math.log);
    this.phi = new Float64Array(N1 * N2); this.psi = new Float64Array(M1 * M2);
    this.stage = 0; this.it = 0; this.total = 0; this.err = 1; this.done = false;
    this.totalIts = SCHED.reduce((a, s) => a + s[1], 0);
    this.setEps(SCHED[0][0]);
  }
  Solver.prototype.setEps = function (eps) {
    this.eps = eps;
    this.KST1 = kern(xs1, yt1, eps); this.KST2 = kern(xs2, yt2, eps);
    this.KTS1 = kern(yt1, xs1, eps); this.KTS2 = kern(yt2, xs2, eps);
  };
  Solver.prototype.lseS = function (logw) { // over target, result on source grid
    return lse(this.psi, logw || this.lnu, M1, M2, N1, N2, this.KST2, this.KST1, this.eps);
  };
  Solver.prototype.iterate = function (n) {
    for (let k = 0; k < n && !this.done; k++) {
      const e = this.eps;
      const o = this.lseS();
      for (let i = 0; i < o.length; i++) this.phi[i] = -e * o[i];
      const o2 = lse(this.phi, this.lmu, N1, N2, M1, M2, this.KTS2, this.KTS1, e);
      for (let j = 0; j < o2.length; j++) this.psi[j] = -e * o2[j];
      this.it++; this.total++;
      if (this.it >= SCHED[this.stage][1]) {
        this.stage++; this.it = 0;
        if (this.stage >= SCHED.length) { this.done = true; break; }
        this.setEps(SCHED[this.stage][0]);
      }
    }
    // marginal error on the source side (target side is exact after the psi update)
    const o = this.lseS(); let err = 0;
    for (let i = 0; i < o.length; i++) err += Math.abs(this.mu[i] * Math.exp(this.phi[i] / this.eps + o[i]) - this.mu[i]);
    this.err = err;
    return this;
  };
  Solver.prototype.map = function () { // barycentric projection m(x) and Brenier potential u
    const base = this.lseS();
    const lw1 = new Float64Array(M1 * M2), lw2 = new Float64Array(M1 * M2);
    for (let j1 = 0; j1 < M1; j1++) for (let j2 = 0; j2 < M2; j2++) {
      const j = j1 * M2 + j2; lw1[j] = this.lnu[j] + Math.log(yt1[j1] + 2); lw2[j] = this.lnu[j] + Math.log(yt2[j2] + 1);
    }
    const o1 = this.lseS(lw1), o2 = this.lseS(lw2);
    const m1 = new Float64Array(N1 * N2), m2 = new Float64Array(N1 * N2), u = new Float64Array(N1 * N2);
    let umin = Infinity;
    for (let i1 = 0; i1 < N1; i1++) for (let i2 = 0; i2 < N2; i2++) {
      const i = i1 * N2 + i2;
      m1[i] = Math.exp(o1[i] - base[i]) - 2; m2[i] = Math.exp(o2[i] - base[i]) - 1;
      u[i] = 0.5 * (xs1[i1] ** 2 + xs2[i2] ** 2) - this.phi[i];
      if (u[i] < umin) umin = u[i];
    }
    for (let i = 0; i < u.length; i++) u[i] -= umin;
    return { m1, m2, u };
  };

  function interp(arr, n1, n2, a0, h1, b0, h2, x, y) { // cell-centred bilinear, clamped
    let fi = (x - a0) / h1 - 0.5, fj = (y - b0) / h2 - 0.5;
    fi = Math.min(Math.max(fi, 0), n1 - 1); fj = Math.min(Math.max(fj, 0), n2 - 1);
    let i = Math.min(Math.floor(fi), n1 - 2), j = Math.min(Math.floor(fj), n2 - 2);
    const s = fi - i, t = fj - j;
    return (1 - s) * (1 - t) * arr[i * n2 + j] + s * (1 - t) * arr[(i + 1) * n2 + j] + (1 - s) * t * arr[i * n2 + j + 1] + s * t * arr[(i + 1) * n2 + j + 1];
  }
  const interpS = (a, x, y) => interp(a, N1, N2, S.x0, hs1, S.y0, hs2, x, y);
  const interpT = (a, x, y) => interp(a, M1, M2, T.x0, ht1, T.y0, ht2, x, y);

  function grad(u) { // finite-difference gradient of the surface z = u(x)
    const p1 = new Float64Array(N1 * N2), p2 = new Float64Array(N1 * N2);
    for (let i1 = 0; i1 < N1; i1++) for (let i2 = 0; i2 < N2; i2++) {
      const a = Math.max(i1 - 1, 0), b = Math.min(i1 + 1, N1 - 1), c = Math.max(i2 - 1, 0), d = Math.min(i2 + 1, N2 - 1);
      p1[i1 * N2 + i2] = (u[b * N2 + i2] - u[a * N2 + i2]) / ((b - a) * hs1);
      p2[i1 * N2 + i2] = (u[i1 * N2 + d] - u[i1 * N2 + c]) / ((d - c) * hs2);
    }
    return { p1, p2 };
  }

  // Law of reflection for a vertical parallel beam s = e_z hitting z = u(x).
  function reflect(p1, p2) {
    const q = Math.sqrt(1 + p1 * p1 + p2 * p2);
    const n = [p1 / q, p2 / q, -1 / q];            // unit normal (grad u - e_z)/|.|
    const sn = n[2];                                // s . n with s = (0,0,1)
    return [-2 * sn * n[0], -2 * sn * n[1], 1 - 2 * sn * n[2]]; // t = s - 2 (s.n) n
  }
  const stereo = t => [t[0] / (1 - t[2]), t[1] / (1 - t[2])]; // far-field coordinate y

  // Trace rays off z = u(x) (gradient P, times kap) with the law of reflection; bin proj(t) over domain D.
  function raytrace(f, P, R1, R2, k, D, kap, proj) {
    const hist = new Float64Array(R1 * R2); let inside = 0, tot = 0, seed = 12345;
    for (let i1 = 0; i1 < N1; i1++) for (let i2 = 0; i2 < N2; i2++) {
      const w = f[i1 * N2 + i2] / (k * k);
      for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
        seed = seed * 16807 % 2147483647; const ja = seed / 2147483647; seed = seed * 16807 % 2147483647; const jb = seed / 2147483647;
        const x = xs1[i1] + ((a + ja) / k - 0.5) * hs1, y = xs2[i2] + ((b + jb) / k - 0.5) * hs2;
        const t = reflect(kap * interpS(P.p1, x, y), kap * interpS(P.p2, x, y)), Y = proj(t);
        tot += w; if (!Y) continue;
        const c = Math.floor((Y[0] - D.x0) / (D.x1 - D.x0) * R1), r = Math.floor((Y[1] - D.y0) / (D.y1 - D.y0) * R2);
        if (c >= 0 && c < R1 && r >= 0 && r < R2) { hist[c * R2 + r] += w; inside += w; }
      }
    }
    return { hist, frac: inside / tot };
  }

  function energy(mu, nu, mp) { // compare g(m) det Dm with f (densities per unit area)
    const fd = mu.map(v => v / (hs1 * hs2)), gd = nu.map(v => v / (ht1 * ht2));
    const lhs = new Float64Array(N1 * N2); let num = 0, den = 0;
    const { m1, m2 } = mp;
    for (let i1 = 0; i1 < N1; i1++) for (let i2 = 0; i2 < N2; i2++) {
      const a = Math.max(i1 - 1, 0), b = Math.min(i1 + 1, N1 - 1), c = Math.max(i2 - 1, 0), d = Math.min(i2 + 1, N2 - 1);
      const A = (m1[b * N2 + i2] - m1[a * N2 + i2]) / ((b - a) * hs1), B = (m1[i1 * N2 + d] - m1[i1 * N2 + c]) / ((d - c) * hs2);
      const C = (m2[b * N2 + i2] - m2[a * N2 + i2]) / ((b - a) * hs1), D = (m2[i1 * N2 + d] - m2[i1 * N2 + c]) / ((d - c) * hs2);
      const i = i1 * N2 + i2;
      lhs[i] = interpT(gd, m1[i], m2[i]) * (A * D - B * C);
      if (i1 > 1 && i1 < N1 - 2 && i2 > 1 && i2 < N2 - 2) { num += Math.abs(lhs[i] - fd[i]); den += fd[i]; }
    }
    return { fd, lhs, rel: num / den };
  }

  G.OT = { N1, N2, M1, M2, S, T, hs1, hs2, ht1, ht2, xs1, xs2, yt1, yt2, Solver, interpS, interpT, grad, reflect, stereo, raytrace, energy, SCHED };
})(typeof window !== 'undefined' ? window : globalThis);
