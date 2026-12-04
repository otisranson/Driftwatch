/**
 * Driftwatch — information theory applied to the services of a single server.
 *
 * One file, two hosts:
 *   • In a browser (index.html) it renders a live dashboard of a simulated server
 *     that is always on: windows stream in forever, and faults are injected by hand.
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

  /** Six services on one box, each with a baseline level mix and a message generator. */
  const SERVICES = [
    { name: 'nginx', rate: 60, levels: { info: 0.95, warn: 0.04, err: 0.01 } },
    { name: 'api', rate: 40, levels: { debug: 0.2, info: 0.72, warn: 0.06, err: 0.02 } },
    { name: 'postgres', rate: 25, levels: { info: 0.85, warn: 0.12, err: 0.03 } },
    { name: 'redis', rate: 20, levels: { info: 0.97, warn: 0.03 } },
    { name: 'worker', rate: 30, levels: { debug: 0.3, info: 0.6, warn: 0.08, err: 0.02 } },
    { name: 'cron', rate: 6, levels: { info: 0.9, warn: 0.1 } },
  ];

  /**
   * Injectable faults (durations in windows):
   *   • db-incident  postgres flickers into lock contention; api and nginx fail
   *                  one window later (a causal chain for transfer entropy to find).
   *   • retry-storm  the worker gets stuck re-trying one job, spamming an identical
   *                  line (entropy collapses, compression ratio plunges).
   *   • cron-noise   pure decoy: cron's mix changes randomly but affects nobody.
   */
  const FAULTS = {
    'db-incident': { name: 'DB lock contention', services: ['postgres', 'api', 'nginx'], duration: 24 },
    'retry-storm': { name: 'Worker retry storm', services: ['worker'], duration: 18 },
    'cron-noise': { name: 'Cron decoy noise', services: ['cron'], duration: 30 },
  };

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

  /**
   * An endlessly running server. Each step() produces one window of log lines,
   * given the set of fault ids active in that window. Every service (and the fault
   * process) has its own random stream, so injecting one fault never changes the
   * other services' logs.
   */
  function createServer(seed = 42, windowSec = 10) {
    const rngs = SERVICES.map((_, i) => mulberry32(seed * 1009 + i + 1));
    const faultRng = mulberry32(seed * 1009 + 97);
    const t0 = Date.UTC(2026, 0, 1, 9, 0, 0);
    const winMs = windowSec * 1000;
    let w = 0;
    let prevPgSlow = false;
    return {
      windowSec,
      t0,
      get w() {
        return w;
      },
      step(active) {
        const pgRoll = faultRng();
        const cronRoll = faultRng();
        const pgSlow = active.has('db-incident') && pgRoll < 0.55;
        const cronOdd = active.has('cron-noise') && cronRoll < 0.3;
        const storm = active.has('retry-storm');
        const events = [];
        for (let si = 0; si < SERVICES.length; si++) {
          const s = SERVICES[si];
          const rng = rngs[si];
          let levels = s.levels;
          let mode = 'normal';
          if (s.name === 'postgres' && pgSlow) {
            levels = { info: 0.35, warn: 0.45, err: 0.2 };
            mode = 'slow';
          } else if ((s.name === 'api' || s.name === 'nginx') && prevPgSlow) {
            levels = s.name === 'api' ? { debug: 0.1, info: 0.4, warn: 0.15, err: 0.35 } : { info: 0.68, warn: 0.04, err: 0.28 };
            mode = 'slow';
          } else if (s.name === 'worker' && storm) {
            levels = { info: 0.05, warn: 0.95 };
            mode = 'storm';
          } else if (s.name === 'cron' && cronOdd) {
            levels = { info: 0.3, warn: 0.7 };
          }
          const n = Math.max(0, Math.round(s.rate * (0.8 + 0.4 * rng())));
          for (let i = 0; i < n; i++) {
            const level = pickWeighted(rng, levels);
            events.push({ t: t0 + w * winMs + Math.floor(rng() * winMs), service: s.name, level, msg: makeMessage(rng, s.name, level, mode) });
          }
        }
        events.sort((a, b) => a.t - b.t);
        prevPgSlow = pgSlow;
        w++;
        return events;
      },
    };
  }

  /** A fixed-length run with a scripted fault schedule (used by the CLI). */
  function simulate(opts = {}) {
    const o = Object.assign({ seed: 42, windows: 120, windowSec: 10, scenarios: Object.keys(FAULTS) }, opts);
    const W = o.windows;
    const server = createServer(o.seed, o.windowSec);
    const incident = [Math.floor(W * 0.45), Math.floor(W * 0.7)];
    const sched = { 'db-incident': incident, 'retry-storm': [Math.floor(W * 0.82), W], 'cron-noise': [incident[0], W] };
    const ids = o.scenarios.filter((id) => sched[id]);
    const events = [];
    for (let w = 0; w < W; w++) {
      const active = new Set(ids.filter((id) => w >= sched[id][0] && w < sched[id][1]));
      for (const e of server.step(active)) events.push(e);
    }
    // `end` is exclusive; the DB incident reaches one window further because api and nginx lag.
    const faults = ids.map((id) => ({ id, name: FAULTS[id].name, services: FAULTS[id].services, start: sched[id][0], end: sched[id][1] + (id === 'db-incident' ? 1 : 0) }));
    return { events, truth: { faults } };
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
      const raw = j.ts ?? j.t;
      const t = typeof raw === 'number' ? raw : Date.parse(raw);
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

  /** The baseline "code book" q for one service. */
  function baselineModel(baseEvents, alphabet) {
    const c = IT.counts(baseEvents.map((e) => e.level));
    const q = IT.smooth(c, alphabet);
    const qOf = Object.fromEntries(alphabet.map((s, i) => [s, q[i]]));
    const n = baseEvents.length || 1;
    return {
      q,
      qOf,
      baseH: IT.entropy(c),
      maxH: Math.log2(alphabet.length),
      baseMix: Object.fromEntries(alphabet.map((s) => [s, (c.get(s) || 0) / n])),
      surprisal: Object.fromEntries(alphabet.map((s) => [s, -Math.log2(qOf[s])])),
    };
  }

  /** Everything Driftwatch measures about one window of one service. */
  function windowStats(evs, alphabet, model, minEvents = 5) {
    const n = evs.length;
    if (n < minEvents) return { n, gap: true };
    const c = IT.counts(evs.map((e) => e.level));
    const p = IT.smooth(c, alphabet);
    let cross = 0;
    let top = evs[0];
    let topBits = -1;
    for (const e of evs) {
      const bits = -Math.log2(model.qOf[e.level]);
      cross += bits;
      if (bits > topBits) {
        topBits = bits;
        top = e;
      }
    }
    return {
      n,
      gap: false,
      H: IT.entropy(c),
      jsd: IT.jsd(p, model.q),
      kl: IT.kl(p, model.q),
      cross: cross / n, // H(p̂, q); minus H gives D(p̂‖q) exactly
      cr: IT.compressionRatio(evs.map((e) => e.msg).join('\n')),
      mix: Object.fromEntries(alphabet.map((s) => [s, (c.get(s) || 0) / n])),
      top: { bits: topBits, level: top.level, msg: top.msg, t: top.t },
    };
  }

  /** Alarm threshold = this service's own baseline noise, μ + kσ of its baseline JSDs. */
  function noiseFloor(jsds, k, floor = 0.02) {
    const m = mean(jsds);
    const sd = stdev(jsds);
    return { threshold: Math.max(floor, m + k * sd), mean: m, sd };
  }

  /** Batch analysis of a finished log (CLI). Baseline = the first `baseline` windows. */
  function analyze(events, opts = {}) {
    const o = Object.assign({ windowSec: 10, baseline: null, k: 4, minEvents: 5, maxServices: 10 }, opts);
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
      const model = baselineModel(baseEvents, alphabet);
      const windows = wins.map((evs, w) => Object.assign(windowStats(evs, alphabet, model, o.minEvents), { w }));
      const baseWins = windows.slice(0, B).filter((x) => !x.gap);
      const nf = noiseFloor(baseWins.map((x) => x.jsd), o.k);
      for (const x of windows) x.drift = !x.gap && x.jsd > nf.threshold;
      const baseRate = baseEvents.length / (B * o.windowSec);
      return {
        name,
        baseH: model.baseH,
        maxH: model.maxH,
        baseMix: model.baseMix,
        surprisal: model.surprisal,
        threshold: nf.threshold,
        noise: { mean: nf.mean, sd: nf.sd },
        baseCr: mean(baseWins.map((x) => x.cr)),
        baseRate,
        infoRate: model.baseH * baseRate,
        windows,
      };
    });

    return { t0: tMin, windowSec: o.windowSec, W, B, alphabet, services };
  }

  /** Contiguous drifting runs (bridging 1-window gaps) in a list of window stats. */
  function findEpisodes(name, wins) {
    const out = [];
    let cur = null;
    let quiet = 0;
    for (const x of wins) {
      if (x.drift) {
        if (!cur) cur = { service: name, start: x.w, end: x.w, peak: x, wins: [] };
        cur.end = x.w;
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
   * Dependency discovery over 0/1 drift-indicator series, given as [{name, series}].
   * MI says "these move together"; TE (with a shuffle-surrogate significance test)
   * says "the past of X predicts the future of Y beyond Y's own past".
   */
  function dependencies(named, opts = {}) {
    const o = Object.assign({ surrogates: 200, alpha: 0.05, minTE: 0.02, seed: 7 }, opts);
    const rng = mulberry32(o.seed);
    const mi = [];
    const edges = [];
    if (!named.length || named[0].series.length < 8) return { mi, edges };
    for (let i = 0; i < named.length; i++) {
      for (let j = 0; j < named.length; j++) {
        if (i === j) continue;
        const x = named[i].series;
        const y = named[j].series;
        if (i < j) mi.push({ a: named[i].name, b: named[j].name, mi: IT.mutualInfo(x, y) });
        const te = IT.transferEntropy(x, y);
        if (te < o.minTE) continue;
        let beat = 0;
        for (let s = 0; s < o.surrogates; s++) if (IT.transferEntropy(shuffled(x, rng), y) >= te) beat++;
        const p = (beat + 1) / (o.surrogates + 1);
        if (p < o.alpha) edges.push({ from: named[i].name, to: named[j].name, te, p });
      }
    }
    mi.sort((a, b) => b.mi - a.mi);
    edges.sort((a, b) => b.te - a.te);
    return { mi, edges };
  }

  const Driftwatch = { IT, LEVELS, SERVICES, FAULTS, mulberry32, createServer, simulate, parseLogLine, baselineModel, windowStats, noiseFloor, analyze, findEpisodes, dependencies };

  // ════════════════════════════ Browser dashboard (always on) ════════════════════════════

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
    const pad = (n) => String(n).padStart(2, '0');

    const SEED = 42;
    const SEC = 10; // simulated seconds per window
    const VIEW = 120; // windows kept on screen (20 simulated minutes)
    const B = 30; // baseline windows
    const LEAD = 6; // countdown windows between switching a fault on and it starting
    const GAP = 20; // healthy windows between repeats of a fault left switched on
    const alphabet = LEVELS;
    const names = SERVICES.map((s) => s.name);
    const speedOf = () => Math.round(1920 - ((1920 - 250) * Number($('#speed').value)) / 100); // ms per window: 1.92s (slow) … 250ms (fastest)

    const state = {
      server: createServer(SEED, SEC),
      frames: [],
      models: null,
      baseEvents: Object.fromEntries(names.map((n) => [n, []])),
      baseWins: Object.fromEntries(names.map((n) => [n, []])),
      sched: {},
      timer: null,
      logPin: null,
      deps: { mi: [], edges: [] },
      depsAt: -99,
    };
    const now = () => state.server.w; // windows generated so far
    const clock = (w) => new Date(state.server.t0 + w * SEC * 1000).toISOString().slice(11, 19);
    const mmss = (windows) => `${pad(Math.floor((windows * SEC) / 60))}:${pad((windows * SEC) % 60)}`;

    // ── Fault schedule ──
    function scheduleFault(id) {
      const start = Math.max(now() + LEAD, B);
      state.sched[id] = { start, end: start + FAULTS[id].duration };
    }

    // ── One window of simulated time ──
    function tick() {
      const w = now();
      const active = new Set(Object.keys(state.sched).filter((id) => w >= state.sched[id].start && w < state.sched[id].end));
      const events = state.server.step(active);
      const by = Object.fromEntries(names.map((n) => [n, []]));
      for (const e of events) by[e.service].push(e);

      const prev = state.frames[state.frames.length - 1];
      const shade = new Set();
      for (const id of active) for (const s of FAULTS[id].services) shade.add(s);
      if (prev && prev.active.has('db-incident')) {
        shade.add('api');
        shade.add('nginx');
      }
      const frame = { w, active, shade, events: by, stats: {} };

      if (w < B) {
        for (const n of names) {
          for (const e of by[n]) state.baseEvents[n].push(e);
          state.baseWins[n].push(by[n]);
          frame.stats[n] = { w, n: by[n].length, gap: true, learning: true, drift: false };
        }
      } else {
        for (const n of names) {
          const m = state.models[n];
          const x = Object.assign(windowStats(by[n], alphabet, m), { w });
          x.drift = !x.gap && x.jsd > m.threshold;
          frame.stats[n] = x;
        }
      }
      state.frames.push(frame);
      if (state.frames.length > VIEW) state.frames.shift();
      if (w === B - 1) learnBaseline();

      // A fault left switched on recurs after a healthy gap.
      for (const id in state.sched) {
        const s = state.sched[id];
        if (w + 1 >= s.end) {
          s.start = s.end + GAP;
          s.end = s.start + FAULTS[id].duration;
        }
      }
    }

    function setNoise(m) {
      const nf = noiseFloor(m.baseJsd, Number($('#k').value));
      m.threshold = nf.threshold;
      m.noise = { mean: nf.mean, sd: nf.sd };
    }

    function learnBaseline() {
      state.models = {};
      for (const n of names) {
        const m = baselineModel(state.baseEvents[n], alphabet);
        const baseStats = state.baseWins[n].map((evs, w) => Object.assign(windowStats(evs, alphabet, m), { w, learning: true, drift: false }));
        const ok = baseStats.filter((x) => !x.gap);
        m.baseJsd = ok.map((x) => x.jsd);
        m.baseCr = mean(ok.map((x) => x.cr));
        m.baseRate = state.baseEvents[n].length / (B * SEC);
        m.infoRate = m.baseH * m.baseRate;
        setNoise(m);
        state.models[n] = m;
        for (const f of state.frames) if (f.w < B) f.stats[n] = baseStats[f.w];
      }
      renderBaselineTable();
    }

    function refreshDrift() {
      for (const n of names) setNoise(state.models[n]);
      for (const f of state.frames) {
        if (f.w < B) continue;
        for (const n of names) {
          const x = f.stats[n];
          x.drift = !x.gap && x.jsd > state.models[n].threshold;
        }
      }
      state.depsAt = -99;
    }

    // ── Controls ──
    function start() {
      stop();
      state.timer = setInterval(() => {
        tick();
        render();
      }, speedOf());
      $('#play').textContent = 'Stop';
    }
    function stop() {
      if (state.timer) clearInterval(state.timer);
      state.timer = null;
      $('#play').textContent = 'Start';
    }

    // ── Lanes: one scrolling row per service ──
    const LANE_W = 720;
    const LANE_H = 46;
    const bw = LANE_W / VIEW;
    const lanes = {};
    function buildLanes() {
      const host = $('#lanes');
      host.innerHTML = '';
      for (const n of names) {
        const row = doc.createElement('div');
        row.className = 'lane';
        row.innerHTML = `
          <div class="lane-name" title="Show ${esc(n)} in the log tail"><b>${esc(n)}</b><span></span></div>
          <div class="lane-chart"></div>
          <div class="lane-stats"></div>`;
        const svg = svgEl('svg', { viewBox: `0 0 ${LANE_W} ${LANE_H}`, preserveAspectRatio: 'none', class: 'spark' });
        const bgs = [];
        const bars = [];
        for (let j = 0; j < VIEW; j++) {
          const bg = svgEl('rect', { x: j * bw, y: 0, width: bw + 0.3, height: LANE_H, fill: 'transparent' });
          svg.appendChild(bg);
          bgs.push(bg);
        }
        for (let j = 0; j < VIEW; j++) {
          const r = svgEl('rect', { x: j * bw + 0.5, width: Math.max(1, bw - 1), y: LANE_H, height: 0, class: 'bar' });
          r.appendChild(svgEl('title'));
          svg.appendChild(r);
          bars.push(r);
        }
        const thresh = svgEl('line', { x1: 0, x2: LANE_W, y1: -5, y2: -5, class: 'thresh' });
        svg.appendChild(thresh);
        row.querySelector('.lane-chart').appendChild(svg);
        host.appendChild(row);
        lanes[n] = { bgs, bars, thresh, label: row.querySelector('.lane-name span'), stats: row.querySelector('.lane-stats') };
      }
    }

    function renderLanes() {
      const frames = state.frames;
      const offset = VIEW - frames.length;
      for (const n of names) {
        const L = lanes[n];
        const m = state.models && state.models[n];
        let peak = 0;
        for (const f of frames) if (!f.stats[n].gap && f.stats[n].jsd > peak) peak = f.stats[n].jsd;
        const scale = m ? Math.max(m.threshold * 3, peak) : 1;
        for (let j = 0; j < VIEW; j++) {
          const f = frames[j - offset];
          const bg = L.bgs[j];
          const r = L.bars[j];
          if (!f) {
            bg.setAttribute('class', '');
            r.setAttribute('height', 0);
            continue;
          }
          bg.setAttribute('class', f.shade.has(n) ? 'truth-zone' : f.w < B ? 'baseline-zone' : '');
          const x = f.stats[n];
          if (x.gap || !m) {
            r.setAttribute('height', 0);
            continue;
          }
          const h = Math.max(1.5, (x.jsd / scale) * (LANE_H - 4));
          r.setAttribute('y', LANE_H - h);
          r.setAttribute('height', h);
          r.setAttribute('class', 'bar' + (x.learning ? ' base' : x.drift ? ' drift' : ''));
          r.firstChild.textContent = `${n} @ ${clock(f.w)}\nJSD ${fmt(x.jsd, 3)} bits (threshold ${fmt(m.threshold, 3)})\nH ${fmt(x.H)} bits · cross-entropy ${fmt(x.cross)} bits/event\nLZW ratio ${fmt(x.cr)} · ${x.n} events`;
        }
        if (m) {
          const ty = LANE_H - (m.threshold / scale) * (LANE_H - 4);
          L.thresh.setAttribute('y1', ty);
          L.thresh.setAttribute('y2', ty);
          L.label.textContent = `H₀ ${fmt(m.baseH)} / ${fmt(m.maxH, 1)} bits`;
        } else {
          L.label.textContent = 'learning baseline…';
        }
        const last = frames[frames.length - 1];
        const cur = last && last.stats[n];
        if (!m || !cur || cur.gap) {
          L.stats.innerHTML = `<span class="dim">${m ? 'quiet' : 'learning'}</span>`;
          continue;
        }
        const crDrop = cur.cr / m.baseCr;
        L.stats.innerHTML = `
          <span class="${cur.drift ? 'hot' : ''}" title="Jensen–Shannon divergence from baseline">JSD ${fmt(cur.jsd, 3)}</span>
          <span title="Entropy of this window's level mix">H ${fmt(cur.H)}</span>
          <span title="Average surprisal under the baseline code; excess over H is the KL divergence">x-ent ${fmt(cur.cross)}</span>
          <span class="${crDrop < 0.6 ? 'hot' : ''}" title="LZW compressed/raw size of this window's messages">LZW ${fmt(cur.cr)}${crDrop < 0.6 ? ' ↓' : ''}</span>`;
      }
      const w = now();
      $('#clock').textContent = w ? `${clock(w)} · window ${w}` : '';
    }

    // ── Countdown to injected faults ──
    function renderCountdown() {
      const w = now();
      const parts = [];
      if (w < B) parts.push(`<span class="cd-learn">Learning baseline: <b class="cd-num">${mmss(B - w)}</b> left</span>`);
      const ids = Object.keys(state.sched).sort((a, b) => state.sched[a].start - state.sched[b].start);
      for (const id of ids) {
        const s = state.sched[id];
        const f = FAULTS[id];
        if (s.start <= w - 1 && w - 1 < s.end) {
          parts.push(`<span class="cd-live">● ${esc(f.name)}: active, ends in ${mmss(s.end - w)}</span>`);
        } else {
          const n = s.start - w;
          const real = state.timer ? ` · ≈${Math.ceil((n * speedOf()) / 1000)}s real` : '';
          parts.push(`<span class="cd-next">${esc(f.name)} in <b class="cd-num">${mmss(n)}</b> <span class="dim">(${n} window${n === 1 ? '' : 's'}${real})</span></span>`);
        }
      }
      if (!ids.length) parts.push('<span class="dim">No faults injected: the server is healthy and every lane should stay blue. Flip a switch above to inject one.</span>');
      else parts.push('<span class="dim">Faults repeat while switched on.</span>');
      $('#countdown').innerHTML = parts.join('');
    }

    // ── Dependency graph (MI + transfer entropy) ──
    function renderGraph() {
      const dep = state.deps;
      const svg = $('#graph');
      svg.innerHTML = '';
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
        const mx = (x1 + x2) / 2 - uy * 18;
        const my = (y1 + y2) / 2 + ux * 18;
        const path = svgEl('path', {
          d: `M${x1 + ux * 30},${y1 + uy * 30} Q${mx},${my} ${x2 - ux * 32},${y2 - uy * 32}`,
          class: 'te-edge',
          'stroke-width': 1.5 + 8 * e.te,
          'marker-end': 'url(#arrow)',
        });
        path.appendChild(svgEl('title', {}, `T(${e.from} → ${e.to}) = ${fmt(e.te, 3)} bits, p = ${fmt(e.p, 3)}`));
        svg.appendChild(path);
      }
      const last = state.frames[state.frames.length - 1];
      for (const n of names) {
        const [x, y] = pos[n];
        const hot = last && last.stats[n].drift;
        svg.appendChild(svgEl('circle', { cx: x, cy: y, r: 27, class: 'node' + (hot ? ' hot' : '') }));
        svg.appendChild(svgEl('text', { x, y: y + 4, class: 'node-label' }, n));
      }
      $('#edges').innerHTML =
        (dep.edges.length
          ? dep.edges.map((e) => `<li><b>${esc(e.from)} → ${esc(e.to)}</b> <span>T = ${fmt(e.te, 3)} bits</span> <span class="dim">p = ${fmt(e.p, 3)}</span></li>`).join('')
          : '<li class="dim">No significant directed influence in view. Transfer entropy needs drift events to learn from.</li>') +
        dep.mi
          .filter((m) => m.mi >= 0.05)
          .slice(0, 4)
          .map((m) => `<li class="mi"><b>${esc(m.a)} ↔ ${esc(m.b)}</b> <span>I = ${fmt(m.mi, 3)} bits</span></li>`)
          .join('');
    }

    // ── Alerts (episodes within the visible 20 minutes) ──
    function renderAlerts() {
      if (!state.models) {
        $('#alert-count').textContent = 0;
        $('#alerts').innerHTML = '<li class="dim">Learning each service\'s baseline code…</li>';
        return;
      }
      const live = state.frames.filter((f) => f.w >= B);
      const latest = now() - 1;
      const all = names.flatMap((n) => findEpisodes(n, live.map((f) => f.stats[n])));
      all.sort((a, b) => b.end - a.end || b.start - a.start);
      $('#alert-count').textContent = all.length;
      $('#alerts').innerHTML = all.length
        ? all
            .slice(0, 14)
            .map((e) => {
              const m = state.models[e.service];
              const crDrop = e.meanCr / m.baseCr;
              const why = [];
              why.push(`JSD peak ${fmt(e.peak.jsd, 3)} (×${fmt(e.peak.jsd / m.threshold, 1)} its noise floor)`);
              why.push(`cross-entropy ${fmt(e.meanCross)} vs H₀ ${fmt(m.baseH)} bits/event → ${fmt(e.meanCross - m.baseH)} bits of surprise per line`);
              if (e.meanH < m.baseH * 0.6) why.push(`entropy collapsed ${fmt(m.baseH)} → ${fmt(e.meanH)} bits`);
              if (crDrop < 0.6) why.push(`logs became ${fmt(1 / crDrop, 1)}× more compressible (repetition)`);
              const ongoing = e.end === latest;
              return `<li class="${ongoing ? 'ongoing' : ''}">
                <div class="alert-head"><b>${esc(e.service)}</b><span>${clock(e.start)}–${ongoing ? 'now' : clock(e.end + 1)} · ${e.end - e.start + 1} windows</span></div>
                <div class="alert-why">${why.map(esc).join('<br>')}</div>
                <div class="alert-msg" title="Most surprising line: highest self-information under the baseline">
                  <span class="bits">${fmt(e.top.bits, 1)} bits</span> <code>${esc(e.top.msg)}</code></div>
              </li>`;
            })
            .join('')
        : '<li class="dim">No drift in the last 20 minutes. Inject a fault above to see the detectors work.</li>';
    }

    function renderBaselineTable() {
      if (!state.models) {
        $('#baseline').innerHTML = '';
        return;
      }
      $('#baseline').innerHTML =
        `<tr><th>service</th><th>events/s</th><th>H₀ (bits)</th><th>efficiency</th><th>info rate</th><th>LZW</th>${alphabet.map((l) => `<th>I(${l})</th>`).join('')}</tr>` +
        names
          .map((n) => {
            const m = state.models[n];
            return `<tr><td><b>${esc(n)}</b></td><td>${fmt(m.baseRate, 1)}</td><td>${fmt(m.baseH)}</td><td>${fmt((100 * m.baseH) / m.maxH, 0)}%</td><td>${fmt(m.infoRate, 1)} b/s</td><td>${fmt(m.baseCr)}</td>${alphabet
              .map((l) => `<td class="${m.surprisal[l] > 8 ? 'dim' : ''}">${fmt(m.surprisal[l], 1)}</td>`)
              .join('')}</tr>`;
          })
          .join('');
    }

    // ── Log panel: raw lines, each priced in bits under the baseline code ──
    function pickLogService() {
      if (state.logPin) return { name: state.logPin, why: 'pinned: click Auto to follow alerts' };
      const last = state.frames[state.frames.length - 1];
      let best = null;
      if (last && state.models) {
        for (const n of names) {
          const x = last.stats[n];
          const r = x.drift ? x.jsd / state.models[n].threshold : 0;
          if (r && (!best || r > best.r)) best = { name: n, r };
        }
      }
      if (best) return { name: best.name, why: 'drifting now: the detector flagged it' };
      const w = now();
      const next = Object.keys(state.sched)
        .map((id) => ({ id, s: state.sched[id] }))
        .filter((x) => x.s.start >= w)
        .sort((a, b) => a.s.start - b.s.start)[0];
      if (next) return { name: FAULTS[next.id].services[0], why: `next injected fault: ${FAULTS[next.id].name} in ${mmss(next.s.start - w)} (from the injected schedule; the detector doesn't know this)` };
      return { name: names[0], why: 'nothing drifting or scheduled' };
    }

    function mixBar(mix) {
      return `<div class="mix">${alphabet
        .map((l) => (mix[l] > 0 ? `<i class="lv-${l}" style="width:${(100 * mix[l]).toFixed(2)}%" title="${l} ${(100 * mix[l]).toFixed(1)}%"></i>` : ''))
        .join('')}</div>`;
    }

    function renderLogs() {
      const pick = pickLogService();
      const n = pick.name;
      const m = state.models && state.models[n];
      doc.querySelectorAll('#log-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.s === (state.logPin || 'auto')));
      $('#log-follow').innerHTML = `<b>${esc(n)}</b> <span class="dim">· ${esc(pick.why)}</span>`;

      const last = state.frames[state.frames.length - 1];
      const x = last && last.stats[n];
      if (!m) {
        $('#log-math').innerHTML = '<span class="dim">Learning the baseline code…</span>';
      } else if (!x || x.gap) {
        $('#log-math').innerHTML = '<span class="dim">Too few lines in this window to estimate a distribution.</span>';
      } else {
        const kl = x.cross - x.H;
        $('#log-math').innerHTML = `
          <div class="mix-row"><span>baseline q</span>${mixBar(m.baseMix)}<span>H₀ = ${fmt(m.baseH)} bits</span></div>
          <div class="mix-row"><span>this window p̂</span>${mixBar(x.mix)}<span>H(p̂) = ${fmt(x.H)} bits</span></div>
          <div class="kl-line">
            avg surprisal under q, H(p̂,q) = <b>${fmt(x.cross)}</b> − H(p̂) <b>${fmt(x.H)}</b>
            = D(p̂‖q) <b class="${x.drift ? 'hot' : ''}">${fmt(kl, 3)} bits/line</b>
            <span class="dim">· alarm score JSD ${fmt(x.jsd, 3)} vs floor ${fmt(m.threshold, 3)} → ${x.drift ? '<span class="hot">DRIFT</span>' : 'normal'}</span>
          </div>`;
      }

      const lines = [];
      for (let i = state.frames.length - 1; i >= 0 && lines.length < 14; i--) {
        const evs = state.frames[i].events[n];
        for (let k = evs.length - 1; k >= 0 && lines.length < 14; k--) lines.push(evs[k]);
      }
      lines.reverse();
      const maxBits = m ? Math.max(...Object.values(m.surprisal)) : 1;
      $('#log-lines').innerHTML = lines
        .map((e) => {
          const bits = m ? m.surprisal[e.level] : null;
          return `<div class="log-line">
            <span class="ts">${new Date(e.t).toISOString().slice(11, 19)}</span>
            <span class="lv lv-${e.level}">${e.level}</span>
            <span class="sbits" title="self-information −log₂ q(${e.level})"><i style="width:${bits == null ? 0 : ((100 * bits) / maxBits).toFixed(1)}%"></i><em>${bits == null ? '…' : fmt(bits, 1) + 'b'}</em></span>
            <code>${esc(e.msg)}</code></div>`;
        })
        .join('');
    }

    function render() {
      // Surrogate testing is the expensive part; refresh it every few windows.
      if (state.models && now() - state.depsAt >= 4) {
        const live = state.frames.filter((f) => f.w >= B);
        state.deps = dependencies(names.map((n) => ({ name: n, series: live.map((f) => (f.stats[n].drift ? 1 : 0)) })));
        state.depsAt = now();
      }
      renderLanes();
      renderCountdown();
      renderLogs();
      renderAlerts();
      renderGraph();
      $('#meta').textContent = `${names.length} services · ${VIEW}-window view (${(VIEW * SEC) / 60} min) · ${SEC}s windows · baseline ${B} windows`;
    }

    // ── Wiring ──
    $('#play').addEventListener('click', () => (state.timer ? stop() : start()));
    $('#step').addEventListener('click', () => {
      stop();
      tick();
      render();
    });
    $('#speed').addEventListener('input', () => {
      if (state.timer) start();
    });
    $('#k').addEventListener('input', () => ($('#k-val').textContent = $('#k').value));
    $('#k').addEventListener('change', () => {
      if (state.models) refreshDrift();
      render();
    });
    doc.querySelectorAll('[name=scenario]').forEach((x) =>
      x.addEventListener('change', () => {
        if (x.checked) scheduleFault(x.value);
        else delete state.sched[x.value];
        render();
      })
    );
    $('#log-tabs').innerHTML = `<button data-s="auto">Auto</button>` + names.map((n) => `<button data-s="${esc(n)}">${esc(n)}</button>`).join('');
    $('#log-tabs').addEventListener('click', (ev) => {
      const b = ev.target.closest('button');
      if (!b) return;
      state.logPin = b.dataset.s === 'auto' ? null : b.dataset.s;
      renderLogs();
    });
    $('#lanes').addEventListener('click', (ev) => {
      const el = ev.target.closest('.lane-name');
      if (!el) return;
      state.logPin = el.querySelector('b').textContent;
      renderLogs();
      $('#logs-panel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });

    // The machine was already running before you arrived: learn the baseline up front.
    buildLanes();
    for (let i = 0; i < B; i++) tick();
    render();
    start();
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
      for (const e of findEpisodes(s.name, s.windows.slice(result.B))) {
        lines.push(`  ${s.name.padEnd(10)} ${clock(e.start)}–${clock(e.end + 1)}  JSD peak ${f(e.peak.jsd, 3)}  x-ent ${f(e.meanCross)} vs H₀ ${f(s.baseH)}  LZW ${f(e.meanCr)} vs ${f(s.baseCr)}`);
        lines.push(`  ${''.padEnd(10)} most surprising (${f(e.top.bits, 1)} bits): ${e.top.msg.slice(0, 90)}`);
      }
    }
    const dep = dependencies(result.services.map((s) => ({ name: s.name, series: s.windows.map((x) => (x.drift ? 1 : 0)) })));
    lines.push('', 'Directed influence (transfer entropy, shuffle-surrogate p < 0.05)');
    for (const e of dep.edges) lines.push(`  ${e.from.padStart(10)} → ${e.to.padEnd(10)} T = ${f(e.te, 3)} bits  p = ${f(e.p, 3)}`);
    if (!dep.edges.length) lines.push('  none');
    lines.push('', 'Co-movement (mutual information of drift indicators)');
    for (const m of dep.mi.filter((m) => m.mi >= 0.02).slice(0, 6)) lines.push(`  ${m.a.padStart(10)} ↔ ${m.b.padEnd(10)} I = ${f(m.mi, 3)} bits`);
    if (truth && truth.faults.length) {
      lines.push('', 'Ground truth (injected faults)');
      for (const x of truth.faults) lines.push(`  ${x.name.padEnd(20)} ${clock(x.start)}–${clock(x.end)}  [${x.services.join(', ')}]`);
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
        const out = Object.assign({}, result, {
          episodes: result.services.flatMap((s) => findEpisodes(s.name, s.windows.slice(result.B)).map(({ wins, ...e }) => e)),
          dependencies: dependencies(result.services.map((s) => ({ name: s.name, series: s.windows.map((x) => (x.drift ? 1 : 0)) }))),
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
