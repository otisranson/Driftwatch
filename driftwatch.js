/**
 * Driftwatch — information theory applied to the services of a single server.
 *
 * One file, two hosts:
 *   • In a browser (index.html) it renders a live, animated dashboard.
 *   • In Node (`node driftwatch.js`) it prints a text report, and can read
 *     real logs: `journalctl -o json --since -1h | node driftwatch.js --stdin`
 *
 * Every service's log stream is treated as a discrete information source.
 * Each signal Driftwatch shows comes from a classic idea:
 *
 *   Shannon entropy      H(X) = −Σ p log₂ p                 how unpredictable a service is
 *   Self-information     I(x) = −log₂ q(x)                  how surprising one event is
 *   Cross-entropy        H(p̂,q) = H(p̂) + D(p̂‖q)              bits/event the baseline code now needs
 *   KL divergence        D(p‖q) = Σ p log₂(p/q)              wasted bits when the past describes the present
 *   Jensen–Shannon       JSD = ½D(p‖m) + ½D(q‖m)             bounded, symmetric drift score in [0,1]
 *   Mutual information   I(X;Y) = H(X)+H(Y)−H(X,Y)          which services move together
 *   Transfer entropy     T(X→Y) = H(Yₜ₊₁|Yₜ) − H(Yₜ₊₁|Yₜ,Xₜ)   which service drives which
 *   Compression (LZW)    |C(x)| / |x|                       a computable stand-in for Kolmogorov complexity
 */
(function (root) {
  'use strict';

  // ════════════════════════════ Information theory ════════════════════════════

  const IT = {
    counts(xs) {
      const m = new Map();
      for (const x of xs) m.set(x, (m.get(x) || 0) + 1);
      return m;
    },
    total(c) {
      let n = 0;
      for (const v of c.values()) n += v;
      return n;
    },
    /** Shannon entropy of a count table, in bits. */
    entropy(c) {
      const n = IT.total(c);
      let h = 0;
      if (!n) return 0;
      for (const v of c.values()) {
        if (v > 0) {
          const p = v / n;
          h -= p * Math.log2(p);
        }
      }
      return h;
    },
    /** Additive (Krichevsky–Trofimov, α=½) smoothing over a fixed alphabet, so KL never diverges. */
    smooth(c, alphabet, alpha = 0.5) {
      const n = IT.total(c) + alpha * alphabet.length;
      return alphabet.map((s) => ((c.get(s) || 0) + alpha) / n);
    },
    kl(p, q) {
      let d = 0;
      for (let i = 0; i < p.length; i++) if (p[i] > 0) d += p[i] * Math.log2(p[i] / q[i]);
      return d;
    },
    jsd(p, q) {
      const m = p.map((x, i) => (x + q[i]) / 2);
      return 0.5 * IT.kl(p, m) + 0.5 * IT.kl(q, m);
    },
    /** Entropy of the joint distribution of several aligned series. */
    jointEntropy(...series) {
      const n = series[0].length;
      const keys = new Array(n);
      for (let i = 0; i < n; i++) {
        let k = '';
        for (const s of series) k += s[i] + '|';
        keys[i] = k;
      }
      return IT.entropy(IT.counts(keys));
    },
    mutualInfo(x, y) {
      return IT.jointEntropy(x) + IT.jointEntropy(y) - IT.jointEntropy(x, y);
    },
    /** Schreiber's transfer entropy with history length 1: T(X→Y) = H(Y'|Y) − H(Y'|Y,X). */
    transferEntropy(x, y, lag = 1) {
      if (y.length <= lag + 1) return 0;
      const yF = y.slice(lag);
      const yP = y.slice(0, y.length - lag);
      const xP = x.slice(0, x.length - lag);
      const hYgivenY = IT.jointEntropy(yF, yP) - IT.jointEntropy(yP);
      const hYgivenYX = IT.jointEntropy(yF, yP, xP) - IT.jointEntropy(yP, xP);
      return Math.max(0, hYgivenY - hYgivenYX);
    },
    /** Size in bytes of an LZW encoding with growing code width (synchronous, dependency-free). */
    lzwBytes(text) {
      if (!text) return 0;
      const dict = new Map();
      for (let i = 0; i < 256; i++) dict.set(String.fromCharCode(i), i);
      let next = 256;
      let width = 9;
      let bits = 0;
      let w = '';
      for (let i = 0; i < text.length; i++) {
        const ch = String.fromCharCode(text.charCodeAt(i) & 0xff);
        const wc = w + ch;
        if (dict.has(wc)) {
          w = wc;
        } else {
          bits += width;
          if (next < 65536) {
            dict.set(wc, next++);
            if (next > 1 << width) width++;
          }
          w = ch;
        }
      }
      if (w) bits += width;
      return Math.ceil(bits / 8);
    },
    compressionRatio(text) {
      return text ? IT.lzwBytes(text) / text.length : 1;
    },
  };

  // ════════════════════════════ Deterministic randomness ════════════════════════════

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function pickWeighted(rng, weights) {
    let r = rng();
    let last;
    for (const k in weights) {
      last = k;
      r -= weights[k];
      if (r <= 0) return k;
    }
    return last;
  }

  function shuffled(arr, rng) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = a[i];
      a[i] = a[j];
      a[j] = t;
    }
    return a;
  }

  // ════════════════════════════ Simulated server ════════════════════════════

  const LEVELS = ['debug', 'info', 'warn', 'err'];

  /**
   * Six services on one box. Each has a baseline level mix and message generator.
   * Scenarios inject faults at known times so the dashboard has ground truth:
   *   • db-incident  postgres flickers into lock contention; api and nginx fail
   *                  one window later (a causal chain for transfer entropy to find).
   *   • retry-storm  the worker gets stuck re-trying one job, spamming an identical
   *                  line (entropy collapses, compression ratio plunges).
   *   • cron-noise   pure decoy: cron's mix changes randomly but affects nobody.
   */
  const SERVICES = [
    { name: 'nginx', rate: 60, levels: { info: 0.95, warn: 0.04, err: 0.01 } },
    { name: 'api', rate: 40, levels: { debug: 0.2, info: 0.72, warn: 0.06, err: 0.02 } },
    { name: 'postgres', rate: 25, levels: { info: 0.85, warn: 0.12, err: 0.03 } },
    { name: 'redis', rate: 20, levels: { info: 0.97, warn: 0.03 } },
    { name: 'worker', rate: 30, levels: { debug: 0.3, info: 0.6, warn: 0.08, err: 0.02 } },
    { name: 'cron', rate: 6, levels: { info: 0.9, warn: 0.1 } },
  ];

  const ROUTES = ['/api/users', '/api/orders', '/api/cart', '/api/search', '/static/app.js', '/health'];
  const TABLES = ['users', 'orders', 'sessions', 'inventory', 'payments'];
  const JOBS = ['send_email', 'resize_image', 'rebuild_index', 'sync_billing', 'export_csv'];

  function makeMessage(rng, svc, level, mode) {
    const id = () => Math.floor(rng() * 1e6).toString(36);
    const ms = (lo, hi) => Math.round(lo + rng() * (hi - lo));
    const pick = (xs) => xs[Math.floor(rng() * xs.length)];
    switch (svc) {
      case 'nginx': {
        const status = level === 'err' ? pick([502, 504]) : level === 'warn' ? pick([404, 429]) : pick([200, 200, 200, 304, 201]);
        return `10.0.${ms(0, 255)}.${ms(1, 254)} "GET ${pick(ROUTES)}/${id()}" ${status} ${ms(80, 9000)}b ${mode === 'slow' ? ms(900, 5000) : ms(2, 90)}ms`;
      }
      case 'api':
        if (level === 'err') return mode === 'slow' ? `upstream timeout: db pool exhausted after ${ms(3000, 5000)}ms req=${id()}` : `unhandled ${pick(['TypeError', 'RangeError'])} req=${id()}`;
        if (level === 'warn') return `slow handler ${pick(ROUTES)} ${ms(300, 1500)}ms req=${id()}`;
        if (level === 'debug') return `cache ${pick(['hit', 'miss'])} key=${pick(TABLES)}:${id()}`;
        return `${pick(['GET', 'POST', 'PUT'])} ${pick(ROUTES)} ${ms(5, 120)}ms user=${id()}`;
      case 'postgres':
        if (level === 'err') return mode === 'slow' ? `ERROR: deadlock detected on relation ${pick(TABLES)} pid=${ms(1000, 9999)}` : `ERROR: duplicate key value violates unique constraint pid=${ms(1000, 9999)}`;
        if (level === 'warn') return mode === 'slow' ? `LOG: process ${ms(1000, 9999)} still waiting for ShareLock after ${ms(1000, 4000)}ms` : `LOG: duration: ${ms(200, 900)} ms statement: SELECT * FROM ${pick(TABLES)}`;
        return `LOG: checkpoint ${pick(['starting', 'complete'])}: wrote ${ms(5, 900)} buffers (${(rng() * 3).toFixed(1)}%)`;
      case 'redis':
        return level === 'warn' ? `WARNING: memory usage ${ms(70, 90)}% of maxmemory` : `${ms(1, 99)} clients connected, ${ms(1000, 99999)} keys in db0, ops/sec=${ms(200, 2000)}`;
      case 'worker':
        if (mode === 'storm') return 'job 7781 sync_billing failed: ECONNREFUSED 10.0.0.12:443, retrying in 5s';
        if (level === 'err') return `job ${ms(1000, 9999)} ${pick(JOBS)} crashed: ${pick(['OOM', 'timeout', 'ENOENT'])}`;
        if (level === 'warn') return `job ${ms(1000, 9999)} ${pick(JOBS)} retry ${ms(1, 3)}/3`;
        if (level === 'debug') return `poll queue=${pick(JOBS)} depth=${ms(0, 40)}`;
        return `job ${ms(1000, 9999)} ${pick(JOBS)} done in ${ms(20, 4000)}ms`;
      case 'cron':
        return level === 'warn' ? `(${pick(['root', 'www-data'])}) MAIL (mailed ${ms(1, 9)} bytes of output)` : `(${pick(['root', 'www-data'])}) CMD (${pick(['logrotate', 'certbot renew', 'backup.sh', 'tmpreaper'])})`;
      default:
        return `${level} event ${id()}`;
    }
  }

  function simulate(opts = {}) {
    const o = Object.assign({ seed: 42, windows: 120, windowSec: 10, scenarios: ['db-incident', 'retry-storm', 'cron-noise'] }, opts);
    const has = (s) => o.scenarios.includes(s);
    const W = o.windows;
    const winMs = o.windowSec * 1000;
    const t0 = Date.UTC(2026, 0, 1, 9, 0, 0);
    const incident = [Math.floor(W * 0.45), Math.floor(W * 0.7)];
    const stormFrom = Math.floor(W * 0.82);

    // Independent random stream per service (and for the fault schedule), so switching
    // one fault off leaves every other service's logs byte-for-byte identical.
    const rngs = SERVICES.map((_, i) => mulberry32(o.seed * 1009 + i + 1));
    const faultRng = mulberry32(o.seed * 1009 + 97);

    const pgSlow = new Array(W).fill(false);
    for (let w = incident[0]; w < incident[1]; w++) pgSlow[w] = faultRng() < 0.55 && has('db-incident');

    const events = [];
    for (let w = 0; w < W; w++) {
      for (let si = 0; si < SERVICES.length; si++) {
        const s = SERVICES[si];
        const rng = rngs[si];
        let levels = s.levels;
        let mode = 'normal';
        if (s.name === 'postgres' && pgSlow[w]) {
          levels = { info: 0.35, warn: 0.45, err: 0.2 };
          mode = 'slow';
        } else if ((s.name === 'api' || s.name === 'nginx') && w > 0 && pgSlow[w - 1]) {
          levels = s.name === 'api' ? { debug: 0.1, info: 0.4, warn: 0.15, err: 0.35 } : { info: 0.68, warn: 0.04, err: 0.28 };
          mode = 'slow';
        } else if (s.name === 'worker' && has('retry-storm') && w >= stormFrom) {
          levels = { info: 0.05, warn: 0.95 };
          mode = 'storm';
        } else if (s.name === 'cron' && w >= incident[0] && faultRng() < 0.3 && has('cron-noise')) {
          levels = { info: 0.3, warn: 0.7 };
        }
        const n = Math.max(0, Math.round(s.rate * (0.8 + 0.4 * rng())));
        for (let i = 0; i < n; i++) {
          const level = pickWeighted(rng, levels);
          events.push({
            t: t0 + w * winMs + Math.floor(rng() * winMs),
            service: s.name,
            level,
            msg: makeMessage(rng, s.name, level, mode),
          });
        }
      }
    }
    events.sort((a, b) => a.t - b.t);
    // Ground truth. `end` is exclusive; the DB incident reaches one window past
    // postgres because api and nginx feel it one window later.
    const faults = [
      { id: 'db-incident', name: 'DB lock contention', start: incident[0], end: incident[1] + 1, services: ['postgres', 'api', 'nginx'] },
      { id: 'retry-storm', name: 'Worker retry storm', start: stormFrom, end: W, services: ['worker'] },
      { id: 'cron-noise', name: 'Cron decoy noise', start: incident[0], end: W, services: ['cron'] },
    ].filter((f) => has(f.id));
    return {
      events,
      truth: { faults, pgSlowWindows: pgSlow.map((v, i) => (v ? i : -1)).filter((i) => i >= 0) },
    };
  }

  // ════════════════════════════ Ingesting real logs ════════════════════════════

  /** journald PRIORITY (0 emerg … 7 debug) → Driftwatch level. */
  function priorityToLevel(p) {
    const n = Number(p);
    if (n <= 3) return 'err';
    if (n === 4) return 'warn';
    if (n <= 6) return 'info';
    return 'debug';
  }

  /** Parses `journalctl -o json` lines or generic JSONL {ts, service, level, msg}. */
  function parseLogLine(line) {
    let j;
    try {
      j = JSON.parse(line);
    } catch (_) {
      return null;
    }
    if (j.__REALTIME_TIMESTAMP) {
      const unit = (j._SYSTEMD_UNIT || j.SYSLOG_IDENTIFIER || j._COMM || 'unknown').replace(/\.service$/, '');
      const msg = Array.isArray(j.MESSAGE) ? String.fromCharCode(...j.MESSAGE) : String(j.MESSAGE ?? '');
      return { t: Math.floor(Number(j.__REALTIME_TIMESTAMP) / 1000), service: unit, level: priorityToLevel(j.PRIORITY ?? 6), msg };
    }
    if (j.service && (j.ts || j.t)) {
      const t = typeof (j.ts ?? j.t) === 'number' ? j.ts ?? j.t : Date.parse(j.ts ?? j.t);
      const lv = String(j.level || 'info').toLowerCase();
      const level = lv.startsWith('err') || lv === 'fatal' || lv === 'crit' ? 'err' : lv.startsWith('warn') ? 'warn' : lv.startsWith('debug') || lv === 'trace' ? 'debug' : 'info';
      return { t, service: String(j.service), level, msg: String(j.msg ?? j.message ?? '') };
    }
    return null;
  }

  // ════════════════════════════ Analysis ════════════════════════════

  const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
  const stdev = (xs) => {
    const m = mean(xs);
    return Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
  };

  /**
   * Per-window metrics for every service. Baseline = the first `baseline` windows;
   * each service's alarm threshold is its own noise floor (μ + kσ of baseline JSD),
   * so a chatty service and a quiet one are judged on their own terms.
   */
  function analyze(events, opts = {}) {
    const o = Object.assign({ windowSec: 10, baseline: null, k: 4, floor: 0.02, minEvents: 5, maxServices: 10 }, opts);
    if (!events.length) throw new Error('no events');
    const winMs = o.windowSec * 1000;
    let tMin = Infinity;
    let tMax = -Infinity;
    for (const e of events) {
      if (e.t < tMin) tMin = e.t;
      if (e.t > tMax) tMax = e.t;
    }
    const W = Math.floor((tMax - tMin) / winMs) + 1;
    const B = Math.max(3, Math.min(W - 2, o.baseline ?? Math.floor(W * 0.3)));

    // Keep the busiest services (real journals have dozens of one-line units).
    const volume = IT.counts(events.map((e) => e.service));
    const names = [...volume.entries()].sort((a, b) => b[1] - a[1]).slice(0, o.maxServices).map((x) => x[0]);
    const order = SERVICES.map((s) => s.name);
    names.sort((a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99) || a.localeCompare(b));

    const seenLevels = new Set(events.map((e) => e.level));
    const alphabet = LEVELS.filter((l) => seenLevels.has(l));

    const buckets = new Map(names.map((n) => [n, Array.from({ length: W }, () => [])]));
    for (const e of events) {
      const b = buckets.get(e.service);
      if (b) b[Math.floor((e.t - tMin) / winMs)].push(e);
    }

    const services = names.map((name) => {
      const wins = buckets.get(name);
      const baseEvents = wins.slice(0, B).flat();
      const baseCounts = IT.counts(baseEvents.map((e) => e.level));
      const q = IT.smooth(baseCounts, alphabet);
      const qOf = Object.fromEntries(alphabet.map((s, i) => [s, q[i]]));
      const baseH = IT.entropy(baseCounts);

      const windows = wins.map((evs, w) => {
        const n = evs.length;
        if (n < o.minEvents) return { w, n, gap: true };
        const c = IT.counts(evs.map((e) => e.level));
        const p = IT.smooth(c, alphabet);
        let cross = 0;
        let top = evs[0];
        let topBits = -1;
        for (const e of evs) {
          const bits = -Math.log2(qOf[e.level]);
          cross += bits;
          if (bits > topBits) {
            topBits = bits;
            top = e;
          }
        }
        const text = evs.map((e) => e.msg).join('\n');
        return {
          w,
          n,
          gap: false,
          H: IT.entropy(c),
          jsd: IT.jsd(p, q),
          kl: IT.kl(p, q),
          cross: cross / n,
          cr: IT.compressionRatio(text),
          mix: Object.fromEntries(alphabet.map((s) => [s, (c.get(s) || 0) / n])),
          top: { bits: topBits, level: top.level, msg: top.msg, t: top.t },
        };
      });

      const baseWins = windows.slice(0, B).filter((x) => !x.gap);
      const bj = baseWins.map((x) => x.jsd);
      const threshold = Math.max(o.floor, mean(bj) + o.k * stdev(bj));
      for (const x of windows) x.drift = !x.gap && x.jsd > threshold;
      const baseCr = mean(baseWins.map((x) => x.cr));
      const baseRate = baseEvents.length / (B * o.windowSec);

      return {
        name,
        baseH,
        maxH: Math.log2(alphabet.length),
        baseMix: Object.fromEntries(alphabet.map((s) => [s, (baseCounts.get(s) || 0) / (baseEvents.length || 1)])),
        surprisal: Object.fromEntries(alphabet.map((s) => [s, -Math.log2(qOf[s])])),
        threshold,
        noise: { mean: mean(bj), sd: stdev(bj) },
        baseCr,
        baseRate,
        infoRate: baseH * baseRate,
        windows,
      };
    });

    return { t0: tMin, windowSec: o.windowSec, W, B, alphabet, services };
  }

  /** Contiguous drifting runs (bridging 1-window gaps) seen up to window `upto`. */
  function episodes(svc, B, upto) {
    const out = [];
    let cur = null;
    let quiet = 0;
    for (let w = B; w < upto; w++) {
      const x = svc.windows[w];
      if (x.drift) {
        if (!cur) cur = { service: svc.name, start: w, end: w, peak: x, wins: [] };
        cur.end = w;
        cur.wins.push(x);
        if (x.jsd > cur.peak.jsd) cur.peak = x;
        quiet = 0;
      } else if (cur && ++quiet > 1) {
        out.push(cur);
        cur = null;
      }
    }
    if (cur) out.push(cur);
    for (const e of out) {
      e.meanCross = mean(e.wins.map((x) => x.cross));
      e.meanH = mean(e.wins.map((x) => x.H));
      e.meanCr = mean(e.wins.map((x) => x.cr));
      e.top = e.wins.reduce((a, x) => (x.top.bits > a.top.bits ? x : a)).top;
    }
    return out;
  }

  /**
   * Dependency discovery over the 0/1 drift-indicator series of each service.
   * MI says "these move together"; TE (with a shuffle-surrogate significance test)
   * says "the past of X predicts the future of Y beyond Y's own past".
   */
  function dependencies(result, upto, opts = {}) {
    const o = Object.assign({ surrogates: 200, alpha: 0.05, minTE: 0.02, seed: 7 }, opts);
    const rng = mulberry32(o.seed);
    const series = result.services.map((s) => s.windows.slice(0, upto).map((x) => (x.drift ? 1 : 0)));
    const names = result.services.map((s) => s.name);
    const mi = [];
    const edges = [];
    for (let i = 0; i < names.length; i++) {
      for (let j = 0; j < names.length; j++) {
        if (i === j) continue;
        if (i < j) mi.push({ a: names[i], b: names[j], mi: IT.mutualInfo(series[i], series[j]) });
        const te = IT.transferEntropy(series[i], series[j]);
        if (te < o.minTE) continue;
        let beat = 0;
        for (let s = 0; s < o.surrogates; s++) if (IT.transferEntropy(shuffled(series[i], rng), series[j]) >= te) beat++;
        const p = (beat + 1) / (o.surrogates + 1);
        if (p < o.alpha) edges.push({ from: names[i], to: names[j], te, p });
      }
    }
    mi.sort((a, b) => b.mi - a.mi);
    edges.sort((a, b) => b.te - a.te);
    return { mi, edges, H: Object.fromEntries(names.map((n, i) => [n, IT.jointEntropy(series[i])])) };
  }

  const Driftwatch = { IT, LEVELS, SERVICES, mulberry32, simulate, parseLogLine, analyze, episodes, dependencies };

  // ════════════════════════════ Browser dashboard ════════════════════════════

  function mountDashboard(doc) {
    const $ = (sel) => doc.querySelector(sel);
    const NS = 'http://www.w3.org/2000/svg';
    const svgEl = (tag, attrs = {}, text) => {
      const el = doc.createElementNS(NS, tag);
      for (const k in attrs) el.setAttribute(k, attrs[k]);
      if (text != null) el.textContent = text;
      return el;
    };
    const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
    const fmt = (x, d = 2) => (x == null || Number.isNaN(x) ? '—' : x.toFixed(d));

    const state = { result: null, truth: null, upto: 0, timer: null, speed: 220, depsCache: null };

    function clock(w) {
      const d = new Date(state.result.t0 + w * state.result.windowSec * 1000);
      return d.toISOString().slice(11, 19);
    }

    /**
     * Rebuild the data. With keepPosition (toggles, k slider) the playhead stays
     * where it is, so the alerts reflect the change immediately; a new seed restarts.
     */
    function regenerate(keepPosition = false) {
      const wasPlaying = !!state.timer;
      const prevUpto = state.upto;
      stop();
      const seed = Number($('#seed').value) || 1;
      const scenarios = [...doc.querySelectorAll('[name=scenario]:checked')].map((x) => x.value);
      const k = Number($('#k').value);
      const sim = simulate({ seed, scenarios });
      state.result = analyze(sim.events, { baseline: 30, k });
      state.truth = sim.truth;
      state.events = sim.events.length;
      state.upto = keepPosition ? Math.min(state.result.W, Math.max(state.result.B, prevUpto)) : state.result.B;
      state.depsCache = null;
      buildLanes();
      render();
      if (!keepPosition || wasPlaying) play();
      else stop();
    }

    function renderCountdown() {
      const el = $('#countdown');
      const now = state.upto;
      const sec = state.result.windowSec;
      const active = state.truth.faults.filter((f) => f.start < now && now <= f.end);
      const upcoming = state.truth.faults.filter((f) => f.start >= now).sort((a, b) => a.start - b.start);
      const parts = [];
      if (now < state.result.B) parts.push(`<span class="cd-learn">Learning baseline</span>`);
      for (const f of active) parts.push(`<span class="cd-live">● ${esc(f.name)}: active</span>`);
      if (upcoming.length) {
        const f = upcoming[0];
        const n = f.start - now;
        const simT = n * sec;
        const real = state.timer ? ` · ≈${Math.ceil((n * state.speed) / 1000)}s real` : '';
        parts.push(
          `<span class="cd-next">Next fault: <b>${esc(f.name)}</b> in <b class="cd-num">${String(Math.floor(simT / 60)).padStart(2, '0')}:${String(simT % 60).padStart(2, '0')}</b> <span class="dim">(${n} window${n === 1 ? '' : 's'}${real})</span></span>`
        );
      } else if (!active.length) {
        parts.push(`<span class="dim">${state.truth.faults.length ? 'No more faults scheduled' : 'No faults injected: the server is healthy and every lane should stay blue. Flip a switch above to inject one.'}</span>`);
      }
      el.innerHTML = parts.join('');
    }

    function play() {
      stop();
      $('#play').textContent = 'Pause';
      state.timer = setInterval(() => {
        if (state.upto >= state.result.W) return stop();
        state.upto++;
        render();
      }, state.speed);
    }
    function stop() {
      if (state.timer) clearInterval(state.timer);
      state.timer = null;
      $('#play').textContent = state.result && state.upto >= state.result.W ? 'Replay' : 'Play';
    }

    // ── Lanes: one row per service with a JSD timeline ──
    const LANE_W = 720;
    const LANE_H = 46;
    function buildLanes() {
      const host = $('#lanes');
      host.innerHTML = '';
      const { W, B } = state.result;
      for (const s of state.result.services) {
        const row = doc.createElement('div');
        row.className = 'lane';
        row.innerHTML = `
          <div class="lane-name"><b>${esc(s.name)}</b><span>H₀ ${fmt(s.baseH)} / ${fmt(s.maxH, 1)} bits</span></div>
          <div class="lane-chart"></div>
          <div class="lane-stats" data-s="${esc(s.name)}"></div>`;
        const svg = svgEl('svg', { viewBox: `0 0 ${LANE_W} ${LANE_H}`, preserveAspectRatio: 'none', class: 'spark' });
        const bw = LANE_W / W;
        svg.appendChild(svgEl('rect', { x: 0, y: 0, width: B * bw, height: LANE_H, class: 'baseline-zone' }));
        for (const f of state.truth ? state.truth.faults : []) {
          if (!f.services.includes(s.name)) continue;
          const zone = svgEl('rect', { x: f.start * bw, y: 0, width: (f.end - f.start) * bw, height: LANE_H, class: 'truth-zone' });
          zone.appendChild(svgEl('title', {}, `Injected fault: ${f.name}`));
          svg.appendChild(zone);
        }
        const g = svgEl('g');
        s._bars = s.windows.map((x, w) => {
          const r = svgEl('rect', { x: w * bw + 0.5, width: Math.max(1, bw - 1), y: LANE_H, height: 0, class: 'bar' });
          const title = svgEl('title');
          r.appendChild(title);
          g.appendChild(r);
          return r;
        });
        svg.appendChild(g);
        s._scale = Math.max(s.threshold * 3, ...s.windows.filter((x) => !x.gap).map((x) => x.jsd));
        const ty = LANE_H - (s.threshold / s._scale) * (LANE_H - 4);
        svg.appendChild(svgEl('line', { x1: 0, x2: LANE_W, y1: ty, y2: ty, class: 'thresh' }));
        s._cursor = svgEl('line', { x1: 0, x2: 0, y1: 0, y2: LANE_H, class: 'cursor' });
        svg.appendChild(s._cursor);
        row.querySelector('.lane-chart').appendChild(svg);
        host.appendChild(row);
      }
    }

    function renderLanes() {
      const { W, B } = state.result;
      const bw = LANE_W / W;
      for (const s of state.result.services) {
        s.windows.forEach((x, w) => {
          const r = s._bars[w];
          if (w >= state.upto || x.gap) {
            r.setAttribute('height', 0);
            return;
          }
          const h = Math.max(1.5, (x.jsd / s._scale) * (LANE_H - 4));
          r.setAttribute('y', LANE_H - h);
          r.setAttribute('height', h);
          r.setAttribute('class', 'bar' + (w < B ? ' base' : x.drift ? ' drift' : ''));
          r.firstChild.textContent = `${s.name} @ ${clock(w)}\nJSD ${fmt(x.jsd, 3)} bits (threshold ${fmt(s.threshold, 3)})\nH ${fmt(x.H)} bits · cross-entropy ${fmt(x.cross)} bits/event\nLZW ratio ${fmt(x.cr)} · ${x.n} events`;
        });
        s._cursor.setAttribute('x1', state.upto * bw);
        s._cursor.setAttribute('x2', state.upto * bw);
        const cur = s.windows[state.upto - 1];
        const cell = doc.querySelector(`.lane-stats[data-s="${CSS.escape(s.name)}"]`);
        if (!cur || cur.gap) {
          cell.innerHTML = '<span class="dim">quiet</span>';
          continue;
        }
        const crDrop = cur.cr / s.baseCr;
        cell.innerHTML = `
          <span class="${cur.drift ? 'hot' : ''}" title="Jensen–Shannon divergence from baseline">JSD ${fmt(cur.jsd, 3)}</span>
          <span title="Entropy of this window's level mix">H ${fmt(cur.H)}</span>
          <span title="Average surprisal under the baseline code; excess over H is the KL divergence">x-ent ${fmt(cur.cross)}</span>
          <span class="${crDrop < 0.6 ? 'hot' : ''}" title="LZW compressed/raw, relative to baseline">LZW ${fmt(cur.cr)}${crDrop < 0.6 ? ' ↓' : ''}</span>`;
      }
      $('#clock').textContent = `${clock(Math.min(state.upto, W))} · window ${state.upto}/${W}`;
      $('#progress').style.width = `${(100 * state.upto) / W}%`;
    }

    // ── Dependency graph (MI + transfer entropy) ──
    function renderGraph(dep) {
      const svg = $('#graph');
      svg.innerHTML = '';
      const names = state.result.services.map((s) => s.name);
      const cx = 200;
      const cy = 170;
      const R = 125;
      const pos = {};
      names.forEach((n, i) => {
        const a = -Math.PI / 2 + (2 * Math.PI * i) / names.length;
        pos[n] = [cx + R * Math.cos(a), cy + R * Math.sin(a)];
      });
      const defs = svgEl('defs');
      const marker = svgEl('marker', { id: 'arrow', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' });
      marker.appendChild(svgEl('path', { d: 'M0,0 L10,5 L0,10 z', class: 'arrowhead' }));
      defs.appendChild(marker);
      svg.appendChild(defs);
      for (const m of dep.mi) {
        if (m.mi < 0.05) continue;
        const [x1, y1] = pos[m.a];
        const [x2, y2] = pos[m.b];
        const l = svgEl('line', { x1, y1, x2, y2, class: 'mi-edge', 'stroke-width': 1 + 10 * m.mi });
        l.appendChild(svgEl('title', {}, `I(${m.a}; ${m.b}) = ${fmt(m.mi, 3)} bits`));
        svg.appendChild(l);
      }
      for (const e of dep.edges) {
        const [x1, y1] = pos[e.from];
        const [x2, y2] = pos[e.to];
        const dx = x2 - x1;
        const dy = y2 - y1;
        const L = Math.hypot(dx, dy);
        const ux = dx / L;
        const uy = dy / L;
        const bend = 18;
        const mx = (x1 + x2) / 2 - uy * bend;
        const my = (y1 + y2) / 2 + ux * bend;
        const path = svgEl('path', {
          d: `M${x1 + ux * 30},${y1 + uy * 30} Q${mx},${my} ${x2 - ux * 32},${y2 - uy * 32}`,
          class: 'te-edge',
          'stroke-width': 1.5 + 8 * e.te,
          'marker-end': 'url(#arrow)',
        });
        path.appendChild(svgEl('title', {}, `T(${e.from} → ${e.to}) = ${fmt(e.te, 3)} bits, p = ${fmt(e.p, 3)}`));
        svg.appendChild(path);
      }
      for (const n of names) {
        const [x, y] = pos[n];
        const s = state.result.services.find((v) => v.name === n);
        const cur = s.windows[state.upto - 1];
        svg.appendChild(svgEl('circle', { cx: x, cy: y, r: 27, class: 'node' + (cur && cur.drift ? ' hot' : '') }));
        svg.appendChild(svgEl('text', { x, y: y + 4, class: 'node-label' }, n));
      }
      $('#edges').innerHTML =
        (dep.edges.length
          ? dep.edges.map((e) => `<li><b>${esc(e.from)} → ${esc(e.to)}</b> <span>T = ${fmt(e.te, 3)} bits</span> <span class="dim">p = ${fmt(e.p, 3)}</span></li>`).join('')
          : '<li class="dim">No significant directed influence yet — transfer entropy needs drift events to learn from.</li>') +
        dep.mi
          .filter((m) => m.mi >= 0.05)
          .slice(0, 4)
          .map((m) => `<li class="mi"><b>${esc(m.a)} ↔ ${esc(m.b)}</b> <span>I = ${fmt(m.mi, 3)} bits</span></li>`)
          .join('');
    }

    // ── Alerts ──
    function renderAlerts() {
      const { B } = state.result;
      const all = state.result.services.flatMap((s) => episodes(s, B, state.upto).map((e) => Object.assign(e, { svc: s })));
      all.sort((a, b) => b.start - a.start);
      $('#alert-count').textContent = all.length;
      $('#alerts').innerHTML = all.length
        ? all
            .slice(0, 14)
            .map((e) => {
              const s = e.svc;
              const crDrop = e.meanCr / s.baseCr;
              const why = [];
              why.push(`JSD peak ${fmt(e.peak.jsd, 3)} (×${fmt(e.peak.jsd / s.threshold, 1)} its noise floor)`);
              why.push(`cross-entropy ${fmt(e.meanCross)} vs H₀ ${fmt(s.baseH)} bits/event → ${fmt(e.meanCross - s.baseH)} bits of surprise per line`);
              if (e.meanH < s.baseH * 0.6) why.push(`entropy collapsed ${fmt(s.baseH)} → ${fmt(e.meanH)} bits`);
              if (crDrop < 0.6) why.push(`logs became ${fmt(1 / crDrop, 1)}× more compressible (repetition)`);
              return `<li>
                <div class="alert-head"><b>${esc(s.name)}</b><span>${clock(e.start)}–${clock(e.end + 1)} · ${e.end - e.start + 1} windows</span></div>
                <div class="alert-why">${why.map(esc).join('<br>')}</div>
                <div class="alert-msg" title="Most surprising line: highest self-information under the baseline">
                  <span class="bits">${fmt(e.top.bits, 1)} bits</span> <code>${esc(e.top.msg)}</code></div>
              </li>`;
            })
            .join('')
        : '<li class="dim">No drift yet. Baseline windows (shaded) define each service\'s normal code.</li>';
    }

    function renderBaselineTable() {
      $('#baseline').innerHTML =
        `<tr><th>service</th><th>events/s</th><th>H₀ (bits)</th><th>efficiency</th><th>info rate</th><th>LZW</th>${state.result.alphabet.map((l) => `<th>I(${l})</th>`).join('')}</tr>` +
        state.result.services
          .map(
            (s) => `<tr><td><b>${esc(s.name)}</b></td><td>${fmt(s.baseRate, 1)}</td><td>${fmt(s.baseH)}</td><td>${fmt((100 * s.baseH) / s.maxH, 0)}%</td><td>${fmt(s.infoRate, 1)} b/s</td><td>${fmt(s.baseCr)}</td>${state.result.alphabet
              .map((l) => `<td class="${s.surprisal[l] > 8 ? 'dim' : ''}">${fmt(s.surprisal[l], 1)}</td>`)
              .join('')}</tr>`
          )
          .join('');
    }

    let lastDepsAt = -1;
    function render() {
      renderLanes();
      renderCountdown();
      renderAlerts();
      // Surrogate testing is the expensive part; refresh it every few windows.
      if (state.depsCache == null || state.upto - lastDepsAt >= 4 || state.upto >= state.result.W) {
        state.depsCache = dependencies(state.result, state.upto);
        lastDepsAt = state.upto;
      }
      renderGraph(state.depsCache);
      if (state.upto === state.result.B || !$('#baseline').children.length) renderBaselineTable();
      $('#meta').textContent = `${state.events.toLocaleString()} log lines · ${state.result.services.length} services · ${state.result.W} windows × ${state.result.windowSec}s · baseline ${state.result.B} windows`;
    }

    $('#play').addEventListener('click', () => {
      if (state.timer) return stop();
      if (state.upto >= state.result.W) {
        state.upto = state.result.B;
        state.depsCache = null;
      }
      play();
    });
    $('#step').addEventListener('click', () => {
      stop();
      if (state.upto < state.result.W) state.upto++;
      render();
    });
    $('#end').addEventListener('click', () => {
      stop();
      state.upto = state.result.W;
      state.depsCache = null;
      render();
      stop();
    });
    $('#regen').addEventListener('click', () => regenerate(false));
    $('#random').addEventListener('click', () => {
      $('#seed').value = Math.floor(Math.random() * 99999);
      regenerate(false);
    });
    $('#k').addEventListener('input', () => ($('#k-val').textContent = $('#k').value));
    $('#k').addEventListener('change', () => regenerate(true));
    doc.querySelectorAll('[name=scenario]').forEach((x) => x.addEventListener('change', () => regenerate(true)));
    $('#speed').addEventListener('input', () => {
      state.speed = 520 - Number($('#speed').value);
      if (state.timer) play();
    });
    state.speed = 520 - Number($('#speed').value);
    regenerate();
  }

  // ════════════════════════════ Node CLI ════════════════════════════

  function cliReport(result, truth) {
    const lines = [];
    const f = (x, d = 2) => (x == null ? '—' : x.toFixed(d));
    const clock = (w) => new Date(result.t0 + w * result.windowSec * 1000).toISOString().slice(11, 19);
    const blocks = '▁▂▃▄▅▆▇█';
    lines.push('DRIFTWATCH — information-theoretic view of one server', '');
    lines.push(`${result.services.length} services, ${result.W} windows × ${result.windowSec}s, baseline = first ${result.B} windows`, '');
    lines.push('service      ev/s   H₀ bits  eff   info b/s  LZW   threshold');
    for (const s of result.services) {
      lines.push(`${s.name.padEnd(12)} ${f(s.baseRate, 1).padStart(5)}  ${f(s.baseH).padStart(6)}  ${f((100 * s.baseH) / s.maxH, 0).padStart(3)}%  ${f(s.infoRate, 1).padStart(7)}  ${f(s.baseCr)}  ${f(s.threshold, 3)}`);
    }
    lines.push('', 'Drift timeline (Jensen–Shannon divergence vs baseline; ! = above noise floor)');
    const cols = Math.min(result.W, 100);
    const per = Math.ceil(result.W / cols);
    for (const s of result.services) {
      let line = '';
      for (let c = 0; c * per < result.W; c++) {
        const ws = s.windows.slice(c * per, (c + 1) * per).filter((x) => !x.gap);
        if (!ws.length) {
          line += ' ';
          continue;
        }
        const j = Math.max(...ws.map((x) => x.jsd));
        line += ws.some((x) => x.drift) && c * per >= result.B ? '!' : blocks[Math.min(7, Math.floor((j / (s.threshold * 2)) * 7))];
      }
      lines.push(`${s.name.padEnd(12)} ${line}`);
    }
    lines.push('', 'Episodes');
    for (const s of result.services) {
      for (const e of episodes(s, result.B, result.W)) {
        lines.push(`  ${s.name.padEnd(10)} ${clock(e.start)}–${clock(e.end + 1)}  JSD peak ${f(e.peak.jsd, 3)}  x-ent ${f(e.meanCross)} vs H₀ ${f(s.baseH)}  LZW ${f(e.meanCr)} vs ${f(s.baseCr)}`);
        lines.push(`  ${''.padEnd(10)} most surprising (${f(e.top.bits, 1)} bits): ${e.top.msg.slice(0, 90)}`);
      }
    }
    const dep = dependencies(result, result.W);
    lines.push('', 'Directed influence (transfer entropy, shuffle-surrogate p < 0.05)');
    for (const e of dep.edges) lines.push(`  ${e.from.padStart(10)} → ${e.to.padEnd(10)} T = ${f(e.te, 3)} bits  p = ${f(e.p, 3)}`);
    if (!dep.edges.length) lines.push('  none');
    lines.push('', 'Co-movement (mutual information of drift indicators)');
    for (const m of dep.mi.filter((m) => m.mi >= 0.02).slice(0, 6)) lines.push(`  ${m.a.padStart(10)} ↔ ${m.b.padEnd(10)} I = ${f(m.mi, 3)} bits`);
    if (truth && truth.faults.length) {
      lines.push('', 'Ground truth (injected faults)');
      for (const f of truth.faults) lines.push(`  ${f.name.padEnd(20)} ${clock(f.start)}–${clock(f.end)}  [${f.services.join(', ')}]`);
    }
    return lines.join('\n');
  }

  function runCli() {
    const argv = process.argv.slice(2);
    const opt = { seed: 42, windowSec: 10, baseline: null, k: 4, stdin: false, json: false };
    for (let i = 0; i < argv.length; i++) {
      const a = argv[i];
      if (a === '--seed') opt.seed = Number(argv[++i]);
      else if (a === '--window') opt.windowSec = Number(argv[++i]);
      else if (a === '--baseline') opt.baseline = Number(argv[++i]);
      else if (a === '--k') opt.k = Number(argv[++i]);
      else if (a === '--stdin') opt.stdin = true;
      else if (a === '--json') opt.json = true;
      else {
        console.log('usage: node driftwatch.js [--seed N] [--k 4] [--window 10] [--baseline N] [--json]\n       journalctl -o json --since -1h | node driftwatch.js --stdin [--window 60]');
        process.exit(a === '-h' || a === '--help' ? 0 : 1);
      }
    }
    const finish = (events, truth) => {
      const result = analyze(events, { windowSec: opt.windowSec, baseline: opt.baseline ?? (opt.stdin ? null : 30), k: opt.k });
      if (opt.json) {
        const dep = dependencies(result, result.W);
        const out = Object.assign({}, result, {
          episodes: result.services.flatMap((s) => episodes(s, result.B, result.W).map(({ wins, ...e }) => e)),
          dependencies: dep,
        });
        console.log(JSON.stringify(out, null, 2));
      } else {
        console.log(cliReport(result, truth));
      }
    };
    if (!opt.stdin) {
      const sim = simulate({ seed: opt.seed, windowSec: opt.windowSec });
      return finish(sim.events, sim.truth);
    }
    let buf = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', (d) => (buf += d));
    process.stdin.on('end', () => {
      const events = buf.split('\n').map(parseLogLine).filter(Boolean);
      if (!events.length) {
        console.error('driftwatch: no parsable log lines on stdin');
        process.exit(1);
      }
      finish(events, null);
    });
  }

  // ════════════════════════════ Exports / boot ════════════════════════════

  if (typeof module === 'object' && module.exports) {
    module.exports = Driftwatch;
    if (typeof require === 'function' && require.main === module) runCli();
  } else {
    root.Driftwatch = Driftwatch;
    if (root.document) {
      const boot = () => root.document.getElementById('app') && mountDashboard(root.document);
      if (root.document.readyState === 'loading') root.document.addEventListener('DOMContentLoaded', boot);
      else boot();
    }
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
