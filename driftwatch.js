/**
 * Driftwatch — information theory applied to `top`.
 *
 * One file, two hosts:
 *   • In a browser (index.html) it runs a simulated server: processes, CPU, memory and
 *     socket connections stream in forever, and faults are injected by hand.
 *   • In Node (`node driftwatch.js --open`) it watches this machine: it samples /proc
 *     every second, reads systemd's daemons and the socket table, and serves the same
 *     dashboard on 127.0.0.1.
 *
 * Every service is treated as two discrete information sources: its CPU state each
 * second (idle, light, busy, heavy, multi-core) and its memory trend (shrink, flat, grow).
 *
 *   Shannon entropy      H(X) = −Σ p log₂ p                 how varied a service's CPU behaviour is
 *   Self-information     I(x) = −log₂ q(x)                  how surprising one second is
 *   Cross-entropy        H(p̂,q) = H(p̂) + D(p̂‖q)              bits/sample the usual code now needs
 *   KL divergence        D(p‖q) = Σ p log₂(p/q)              wasted bits when the past describes the present
 *   Jensen–Shannon       JSD = ½D(p‖m) + ½D(q‖m)             bounded, symmetric drift score in [0,1]
 *   Mutual information   I(X;Y) = H(X)+H(Y)−H(X,Y)          which services drift together
 *   Transfer entropy     T(X→Y) = H(Yₜ₊₁|Yₜ) − H(Yₜ₊₁|Yₜ,Xₜ)   which service's trouble spreads to which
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

  // ════════════════════════════ Resource states ════════════════════════════

  /** A second of CPU (100% = one core) becomes one of five states. */
  const CPU_STATES = [
    ['idle', 1],
    ['light', 10],
    ['busy', 50],
    ['heavy', 150],
    ['multi-core', Infinity],
  ];
  const CPU_ALPHA = CPU_STATES.map((x) => x[0]);
  const cpuState = (c) => CPU_ALPHA[CPU_STATES.findIndex((x) => c < x[1])];
  /** A second's change in resident memory (MiB/s) becomes shrink, flat or grow. */
  const MEM_ALPHA = ['shrink', 'flat', 'grow'];
  const memState = (d) => (d > 0.5 ? 'grow' : d < -0.5 ? 'shrink' : 'flat');
  const WIN_SEC = 60; // one drift window = one minute
  const HISTORY_SEC = 1800; // 30 minutes of samples are kept and form the baseline

  const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
  const median = (xs) => {
    if (!xs.length) return 0;
    const s = xs.slice().sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };

  /**
   * Alarm threshold from the windows' own scores: median + k·σ, with σ estimated from the
   * median absolute deviation so a minority of bad minutes can't raise the bar, and a small
   * margin so a perfectly steady service can't alarm on rounding.
   */
  function noiseFloor(xs, k, margin = 0.03) {
    if (!xs.length) return { threshold: Infinity, center: 0, spread: 0 };
    const m = median(xs);
    const sd = 1.4826 * median(xs.map((x) => Math.abs(x - m)));
    return { threshold: Math.max(m + k * sd, m + margin), center: m, spread: sd };
  }

  const subCounts = (a, b) => {
    const out = new Map(a);
    if (b) for (const [k, v] of b) out.set(k, (out.get(k) || 0) - v);
    return out;
  };

  /**
   * Everything Driftwatch measures about one service over the sample history.
   * Samples are { t, m: Map(name → { cpu, rss }) }. Windows are calendar minutes;
   * each is compared with all the other minutes (leave-one-out), so the baseline
   * is simply "the last half hour".
   */
  function analyzeLane(name, samples, o) {
    const n = samples.length;
    const cpu = new Array(n);
    const rss = new Array(n);
    const cs = new Array(n);
    const ms = new Array(n);
    let prev = null;
    for (let i = 0; i < n; i++) {
      const v = samples[i].m.get(name);
      cpu[i] = v ? v.cpu : 0;
      rss[i] = v ? v.rss : null;
      cs[i] = cpuState(cpu[i]);
      ms[i] = rss[i] == null || prev == null ? 'flat' : memState((rss[i] - prev) / o.interval);
      if (rss[i] != null) prev = rss[i];
    }
    const winMs = WIN_SEC * 1000;
    const wins = [];
    for (let i = 0; i < n; i++) {
      const id = Math.floor(samples[i].t / winMs);
      let w = wins[wins.length - 1];
      if (!w || w.id !== id) {
        w = { id, t: id * winMs, start: i, end: i, cc: new Map(), mc: new Map() };
        wins.push(w);
      }
      w.end = i + 1;
      w.cc.set(cs[i], (w.cc.get(cs[i]) || 0) + 1);
      w.mc.set(ms[i], (w.mc.get(ms[i]) || 0) + 1);
    }
    const full = WIN_SEC / o.interval;
    for (let i = 0; i < wins.length; i++) wins[i].complete = i < wins.length - 1 && wins[i].end - wins[i].start >= full * 0.5;
    const tc = new Map();
    const tm = new Map();
    for (const w of wins) {
      if (!w.complete) continue;
      for (const [k, v] of w.cc) tc.set(k, (tc.get(k) || 0) + v);
      for (const [k, v] of w.mc) tm.set(k, (tm.get(k) || 0) + v);
    }
    const scored = wins.filter((w) => w.complete);
    const last = wins[wins.length - 1];
    // The current minute is judged once it is three-quarters done: earlier, anything a service does
    // at a fixed second of each minute (cron waking at :00) would look like drift.
    const minPartial = Math.max(3, Math.round(0.75 * full));
    if (last && !last.complete && last.end - last.start >= minPartial) scored.push(last);
    for (const w of scored) {
      const qc = IT.smooth(w.complete ? subCounts(tc, w.cc) : tc, CPU_ALPHA);
      const qm = IT.smooth(w.complete ? subCounts(tm, w.mc) : tm, MEM_ALPHA);
      w.jsdC = IT.jsd(IT.smooth(w.cc, CPU_ALPHA), qc);
      w.jsdM = IT.jsd(IT.smooth(w.mc, MEM_ALPHA), qm);
      w.H = IT.entropy(w.cc);
      // Cross-entropy: the average surprisal of this minute's seconds under the rest of the history.
      let cross = 0;
      let top = null;
      for (let i = w.start; i < w.end; i++) {
        const bits = -Math.log2(qc[CPU_ALPHA.indexOf(cs[i])]);
        cross += bits;
        if (!top || bits > top.bits) top = { bits, state: cs[i], cpu: cpu[i], t: samples[i].t };
      }
      w.cross = cross / (w.end - w.start);
      w.top = top;
      const r = rss.slice(w.start, w.end).filter((x) => x != null);
      w.memDelta = r.length > 1 ? r[r.length - 1] - r[0] : 0;
      w.meanCpu = mean(cpu.slice(w.start, w.end));
    }
    const done = wins.filter((w) => w.complete && w.jsdC != null);
    let model = null;
    if (done.length >= 5) {
      const fc = noiseFloor(done.map((w) => w.jsdC), o.k);
      const fm = noiseFloor(done.map((w) => w.jsdM), o.k);
      for (const w of scored) {
        w.driftC = w.jsdC > fc.threshold;
        w.driftM = w.jsdM > fm.threshold && w.memDelta !== 0;
        w.drift = w.driftC || w.driftM;
      }
      const q = IT.smooth(tc, CPU_ALPHA);
      const nTotal = IT.total(tc) || 1;
      model = {
        H: IT.entropy(tc),
        maxH: Math.log2(CPU_ALPHA.length),
        memH: IT.entropy(tm),
        mix: CPU_ALPHA.map((a) => (tc.get(a) || 0) / nTotal),
        surprisal: Object.fromEntries(CPU_ALPHA.map((a, i) => [a, -Math.log2(q[i])])),
        floorC: fc,
        floorM: fm,
        meanCpu: mean(cpu),
        meanRss: mean(rss.filter((x) => x != null)),
        minutes: done.length,
      };
    }
    return { name, cpu, rss, cs, ms, wins, model, now: scored[scored.length - 1] || null };
  }

  /** Runs of drifting minutes (bridging a single quiet minute) for one service. */
  function findEpisodes(lane) {
    const out = [];
    let cur = null;
    let quiet = 0;
    for (const w of lane.wins) {
      if (w.drift) {
        if (!cur) cur = { service: lane.name, start: w, end: w, wins: [] };
        cur.end = w;
        cur.wins.push(w);
        quiet = 0;
      } else if (cur && w.jsdC != null && ++quiet > 1) {
        out.push(cur);
        cur = null;
      }
    }
    if (cur) out.push(cur);
    for (const e of out) {
      e.peak = e.wins.reduce((a, w) => (w.jsdC > a.jsdC ? w : a));
      e.cpu = e.wins.some((w) => w.driftC);
      e.mem = e.wins.some((w) => w.driftM);
      e.meanCross = mean(e.wins.map((w) => w.cross));
      e.meanH = mean(e.wins.map((w) => w.H));
      e.meanCpu = mean(e.wins.map((w) => w.meanCpu));
      e.memDelta = e.wins.reduce((a, w) => a + w.memDelta, 0);
      e.top = e.wins.reduce((a, w) => (w.top && (!a || w.top.bits > a.bits) ? w.top : a), null);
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

  // ════════════════════════════ Simulated server ════════════════════════════

  /**
   * Six services on one box. cpu: typical %CPU; rss: MiB; procs: [cmd, share of CPU, share of RSS].
   * The worker alternates short jobs with idle time and cron wakes briefly every minute,
   * so "normal" already has some texture.
   */
  const SERVICES = [
    { name: 'nginx', user: 'www-data', unit: 'nginx.service', desc: 'A high performance web server', cpu: 6, rss: 64, procs: [['nginx: master process /usr/sbin/nginx', 0.04, 0.12], ['nginx: worker process', 0.24, 0.22], ['nginx: worker process', 0.24, 0.22], ['nginx: worker process', 0.24, 0.22], ['nginx: worker process', 0.24, 0.22]] },
    { name: 'api', user: 'app', unit: 'api.service', desc: 'Orders API', cpu: 22, rss: 310, procs: [['node /srv/api/server.js', 0.15, 0.3], ['node /srv/api/server.js --cluster-worker', 0.85, 0.7]] },
    { name: 'postgres', user: 'postgres', unit: 'postgresql@16-main.service', desc: 'PostgreSQL Cluster 16-main', cpu: 9, rss: 480, procs: [['/usr/lib/postgresql/16/bin/postgres -D /var/lib/postgresql/16/main', 0.05, 0.3], ['postgres: 16/main: checkpointer', 0.05, 0.1], ['postgres: 16/main: walwriter', 0.05, 0.05], ['postgres: 16/main: app orders [local] SELECT', 0.3, 0.2], ['postgres: 16/main: app orders [local] idle', 0.3, 0.2], ['postgres: 16/main: app jobs [local] idle', 0.25, 0.15]] },
    { name: 'redis', user: 'redis', unit: 'redis-server.service', desc: 'Advanced key-value store', cpu: 2.5, rss: 140, procs: [['/usr/bin/redis-server 127.0.0.1:6379', 1, 1]] },
    { name: 'worker', user: 'app', unit: 'worker.service', desc: 'Background job worker', cpu: 14, rss: 230, procs: [['python3 /srv/worker/run.py', 0.2, 0.4], ['python3 /srv/worker/run.py --child 1', 0.4, 0.3], ['python3 /srv/worker/run.py --child 2', 0.4, 0.3]] },
    { name: 'cron', user: 'root', unit: 'cron.service', desc: 'Regular background program processing daemon', cpu: 0.1, rss: 4, procs: [['/usr/sbin/cron -f -P', 1, 1]] },
  ];
  const BACKGROUND = [
    { name: 'systemd', user: 'root', unit: 'init.scope', cpu: 0.3, rss: 14, cmd: '/sbin/init' },
    { name: 'systemd-journald', user: 'root', unit: 'systemd-journald.service', cpu: 0.8, rss: 40, cmd: '/usr/lib/systemd/systemd-journald', desc: 'Journal Service' },
    { name: 'sshd', user: 'root', unit: 'ssh.service', cpu: 0.02, rss: 9, cmd: 'sshd: /usr/sbin/sshd -D [listener] 0 of 10-100 startups', desc: 'OpenBSD Secure Shell server' },
    { name: 'systemd-logind', user: 'root', unit: 'systemd-logind.service', cpu: 0.02, rss: 8, cmd: '/usr/lib/systemd/systemd-logind', desc: 'User Login Management' },
    { name: 'dbus-daemon', user: 'messagebus', unit: 'dbus.service', cpu: 0.05, rss: 6, cmd: '@dbus-daemon --system --address=systemd: --nofork', desc: 'D-Bus System Message Bus' },
    { name: 'kernel', user: 'root', unit: '', cpu: 0.6, rss: 0, cmd: '[kworker/u16:2-events_unbound]', kthread: true },
  ];

  /**
   * Injectable faults (durations in one-minute windows):
   *   • db-incident  postgres runs away with CPU in some minutes; api and nginx back up one
   *                  minute later (a causal chain for transfer entropy to find).
   *   • mem-leak     the worker's memory climbs steadily while its CPU looks normal: only the
   *                  memory source notices. It restarts when the fault ends.
   *   • cron-noise   pure decoy: cron's CPU jumps around at random but affects nobody.
   */
  const FAULTS = {
    'db-incident': { name: 'Runaway query', services: ['postgres', 'api', 'nginx'], duration: 12 },
    'mem-leak': { name: 'Worker memory leak', services: ['worker'], duration: 8 },
    'cron-noise': { name: 'Cron decoy noise', services: ['cron'], duration: 14 },
  };

  /** An endlessly running server. step(active) advances one second and returns one sample. */
  function createMachine(seed = 42) {
    const rng = mulberry32(seed * 1009 + 1);
    const winRng = mulberry32(seed * 1009 + 2); // per-minute fault rolls: their own stream
    const t0 = Date.UTC(2026, 0, 1, 9, 0, 0);
    const NCPU = 8;
    let i = 0;
    let win = -1;
    let pgSlow = false;
    let prevPgSlow = false;
    let cronOdd = false;
    const rss = Object.fromEntries([...SERVICES, ...BACKGROUND].map((s) => [s.name, s.rss]));
    let job = 0; // seconds left in the worker's current job
    let gc = 0;
    let load = 1.2;
    let leaking = false;
    let pid = 1000;
    const pids = Object.fromEntries(SERVICES.map((s) => [s.name, s.procs.map(() => pid += 7 + Math.floor(rng() * 40))]));
    const bgPid = Object.fromEntries(BACKGROUND.map((s, k) => [s.name, [1, 311, 902, 870, 655, 88][k]]));
    let last = null;
    const jitter = (base, spread = 0.5) => base * (1 - spread + 2 * spread * rng());

    return {
      t0,
      get i() {
        return i;
      },
      step(active) {
        const w = Math.floor(i / WIN_SEC);
        if (w !== win) {
          win = w;
          prevPgSlow = pgSlow;
          pgSlow = active.has('db-incident') && winRng() < 0.55;
          cronOdd = active.has('cron-noise') && winRng() < 0.35;
        }
        const t = t0 + i * 1000;
        const cpu = {};
        cpu.nginx = jitter(6) + (rng() < 0.03 ? 6 : 0);
        cpu.api = jitter(22, 0.4);
        cpu.postgres = jitter(9, 0.6);
        cpu.redis = jitter(2.5, 0.6);
        if (job <= 0 && rng() < 0.3) job = 2 + Math.floor(rng() * 4); // short, frequent jobs
        cpu.worker = job > 0 ? jitter(32, 0.35) : jitter(0.6, 0.5);
        if (job > 0) job--;
        const backup = i % 60 < 3; // cron wakes each minute to run its jobs: part of normal
        cpu.cron = backup ? jitter(4, 0.4) : 0.05 + 0.1 * rng();
        if (pgSlow) cpu.postgres = 110 + 150 * rng();
        if (prevPgSlow) {
          cpu.api = 70 + 70 * rng();
          cpu.nginx = 25 + 35 * rng();
        }
        if (cronOdd && rng() < 0.7) cpu.cron = 15 + 120 * rng();
        for (const b of BACKGROUND) cpu[b.name] = jitter(b.cpu, 0.6);

        // Memory: api has a garbage-collection sawtooth, postgres and nginx are flat, the worker may leak.
        gc += jitter(0.35, 0.6);
        if (gc > 30) gc = 0;
        rss.api = SERVICES[1].rss + gc;
        rss.postgres = SERVICES[2].rss + (pgSlow ? 60 : 0) + Math.round(rng() * 0.6);
        rss.redis += 0.02;
        const leak = active.has('mem-leak');
        if (leak) rss.worker += 2 + 2 * rng();
        else if (leaking) rss.worker = SERVICES[4].rss; // the leak ends with a restart
        else rss.worker = SERVICES[4].rss + (job > 0 ? 12 : 0);
        leaking = leak;
        rss.cron = backup ? 6 : 4;

        load = load * 0.98 + (Object.values(cpu).reduce((a, b) => a + b, 0) / 100) * 0.02;
        const g = [...SERVICES, ...BACKGROUND].map((s) => [s.name, Math.round(cpu[s.name] * 10) / 10, Math.round(rss[s.name]), s.procs ? s.procs.length : 1]);
        const truth = [];
        if (pgSlow) truth.push('postgres');
        if (prevPgSlow) truth.push('api', 'nginx');
        if (leak) truth.push('worker');
        if (cronOdd) truth.push('cron');
        last = { t, cpu, pgSlow, prevPgSlow, backup, leak };
        i++;
        return { t, g, truth };
      },

      /** What `top`, systemctl and ss would show right now. */
      snapshot() {
        const s = last;
        const procs = [];
        for (const svc of SERVICES) {
          svc.procs.forEach(([cmd, cs, ms], k) => {
            const c = s.cpu[svc.name] * cs * (0.8 + 0.4 * rng());
            procs.push({ pid: pids[svc.name][k], user: svc.user, cpu: c, rss: rss[svc.name] * ms * 2 ** 20, state: c > 30 ? 'R' : 'S', threads: svc.name === 'api' ? 11 : svc.name === 'worker' ? 3 : 1, unit: svc.unit, cmd, prog: svc.name, kthread: false });
          });
        }
        for (const b of BACKGROUND) procs.push({ pid: bgPid[b.name], user: b.user, cpu: s.cpu[b.name], rss: rss[b.name] * 2 ** 20, state: 'S', threads: 1, unit: b.unit, cmd: b.cmd, prog: b.name, kthread: !!b.kthread });
        if (s.backup) procs.push({ pid: 4242, user: 'root', cpu: s.cpu.cron * 0.9, rss: 2 * 2 ** 20, state: 'R', threads: 1, unit: 'cron.service', cmd: '/usr/sbin/CRON -f -P', prog: 'cron', kthread: false });
        const MEM = 16 * 2 ** 30;
        const used = procs.reduce((a, p) => a + p.rss, 0) + 2.1 * 2 ** 30;
        for (const p of procs) p.memPct = (100 * p.rss) / MEM;
        const total = procs.reduce((a, p) => a + p.cpu, 0);
        const daemons = [...SERVICES, ...BACKGROUND.filter((b) => b.desc)].map((d) => {
          const mine = procs.filter((p) => p.unit === d.unit);
          return { unit: d.unit, name: d.name, scope: 'system', active: 'active', sub: 'running', description: d.desc, pids: mine.length, cpu: mine.reduce((a, p) => a + p.cpu, 0), rss: mine.reduce((a, p) => a + p.rss, 0) };
        });
        daemons.push({ unit: 'backup-offsite.service', name: 'backup-offsite', scope: 'system', active: 'failed', sub: 'failed', description: 'Offsite backup upload', pids: 0, cpu: 0, rss: 0 });
        daemons.push({ unit: 'systemd-tmpfiles-setup.service', name: 'systemd-tmpfiles-setup', scope: 'system', active: 'active', sub: 'exited', description: 'Create Volatile Files and Directories', pids: 0, cpu: 0, rss: 0 });
        // Who talks to whom: nginx proxies to the api, which uses postgres and redis.
        const pool = s.pgSlow || s.prevPgSlow ? 24 : 10;
        const edges = [
          { from: 'nginx', to: 'api', n: s.prevPgSlow ? 31 : 8, kinds: { tcp: s.prevPgSlow ? 31 : 8 } },
          { from: 'api', to: 'postgres', n: pool, kinds: { unix: pool } },
          { from: 'api', to: 'redis', n: 4, kinds: { tcp: 4 } },
          { from: 'worker', to: 'postgres', n: 3, kinds: { unix: 3 } },
          { from: 'worker', to: 'redis', n: 2, kinds: { tcp: 2 } },
          { from: 'sshd', to: 'dbus-daemon', n: 1, kinds: { dbus: 1 } },
          { from: 'systemd-logind', to: 'dbus-daemon', n: 1, kinds: { dbus: 1 } },
          { from: 'systemd', to: 'dbus-daemon', n: 1, kinds: { dbus: 1 } },
        ];
        for (const svc of SERVICES) edges.push({ from: svc.name, to: 'systemd-journald', n: 1, kinds: { log: 1 } });
        return {
          t: s.t,
          host: 'demo-server',
          ncpu: NCPU,
          cpu: Math.min(100, total / NCPU),
          load: [load, load * 0.9 + 0.1, load * 0.8 + 0.2],
          uptime: 86400 * 12 + 3600 * 3 + i,
          mem: { total: MEM, avail: MEM - used, swapTotal: 2 * 2 ** 30, swapFree: 2 * 2 ** 30 },
          tasks: procs.length + 140,
          running: procs.filter((p) => p.state === 'R').length + 1,
          procs,
          daemons,
          talk: { edges, hidden: 0 },
        };
      },
    };
  }

  const Driftwatch = { IT, CPU_ALPHA, MEM_ALPHA, cpuState, memState, noiseFloor, analyzeLane, findEpisodes, dependencies, SERVICES, FAULTS, createMachine, mulberry32 };

  // ════════════════════════════ Live server (Node) ════════════════════════════

  /**
   * `node driftwatch.js`: watch this machine. Samples /proc every second, groups processes
   * by systemd service (or program, for anything in a login session), streams the samples
   * to the dashboard over Server-Sent Events and answers /top with processes, daemons and
   * socket connections. All the information theory runs in the page. Listens on 127.0.0.1 only.
   */
  function runServer() {
    const argv = process.argv.slice(2);
    const opt = { port: 8765, open: false, sample: 0.1 };
    for (let i = 0; i < argv.length; i++) {
      const a = argv[i];
      if (a === '--port') opt.port = Number(argv[++i]);
      else if (a === '--open') opt.open = true;
      else if (a === '--sample') opt.sample = Number(argv[++i]);
      else if (a === '--live') continue; // the old flag: live is now the only server mode
      else {
        console.log('usage: node driftwatch.js [--open] [--port 8765] [--sample 0.1]\n\nWatches this machine and serves the dashboard at http://127.0.0.1:<port>/.\nOpen index.html directly (no server) for the simulated demo.');
        process.exit(a === '-h' || a === '--help' ? 0 : 1);
      }
    }
    if (process.platform !== 'linux') {
      console.error('driftwatch: live mode reads /proc and systemd, so it needs Linux. Open index.html for the demo.');
      process.exit(1);
    }
    const http = require('http');
    const fs = require('fs');
    const path = require('path');
    const os = require('os');
    const { spawn } = require('child_process');
    const host = os.hostname();
    const clients = new Set();
    const send = (res, type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify(data)}\n\n`);

    // ── top: processes from /proc, daemons from systemd, CPU as a delta between samples ──
    const { execFile } = require('child_process');
    const NCPU = os.cpus().length;
    const PAGE = 4096;
    const HZ = 100; // USER_HZ: /proc reports CPU time in 1/100 s on Linux
    const users = new Map();
    try {
      for (const l of fs.readFileSync('/etc/passwd', 'utf8').split('\n')) {
        const f = l.split(':');
        if (f.length > 2) users.set(f[2], f[0]);
      }
    } catch (_) {
      /* uids stay numeric */
    }
    const cpuTimes = () => {
      const f = fs.readFileSync('/proc/stat', 'utf8').split('\n')[0].trim().split(/\s+/).slice(1).map(Number);
      return { total: f.slice(0, 8).reduce((a, x) => a + x, 0), idle: f[3] + f[4] }; // user…steal; idle + iowait
    };
    /** A readable program name: comm is cut at 15 chars and is a thread name for some runtimes. */
    const progName = (argv, comm) => {
      const base = (x) => (x || '').split('/').pop();
      let name = base(argv[0]);
      if (/^(python[\d.]*|node|nodejs|perl|ruby|bash|sh|dash)$/.test(name) && argv[1] && !argv[1].startsWith('-')) name = base(argv[1]);
      return name && !/\s/.test(name) && name.length < 40 ? name : comm;
    };
    // cmdline, owner and cgroup don't change during a process's life: read them once per process
    // (keyed by pid + start time), so a 1 s sample only reads each /proc/<pid>/stat.
    const statics = new Map();
    function readProcs() {
      const out = new Map();
      const live = new Set();
      const cpu0 = cpuTimes();
      for (const d of fs.readdirSync('/proc')) {
        if (!/^\d+$/.test(d)) continue;
        try {
          const stat = fs.readFileSync(`/proc/${d}/stat`, 'utf8');
          const close = stat.lastIndexOf(')');
          const comm = stat.slice(stat.indexOf('(') + 1, close);
          const f = stat.slice(close + 2).split(' ');
          const ppid = Number(f[1]);
          const kthread = ppid === 2 || Number(d) === 2;
          const key = `${d}:${f[19]}`; // pid + start time: a reused pid is a new process
          live.add(key);
          let st = statics.get(key);
          // A fresh process may still be exec'ing: re-read its static info until it has a cmdline.
          if (!st || (!st.cmd && !kthread && st.tries < 3)) {
            let argv = [];
            let uid = '0';
            let cg = '';
            if (!kthread) {
              argv = fs.readFileSync(`/proc/${d}/cmdline`, 'utf8').replace(/\0+$/, '').split('\0').filter((x, i) => x || i === 0);
              uid = (/^Uid:\s+(\d+)/m.exec(fs.readFileSync(`/proc/${d}/status`, 'utf8')) || [])[1] || '0';
              cg = fs.readFileSync(`/proc/${d}/cgroup`, 'utf8').trim().split('\n').pop().split('::').pop();
            }
            const segs = cg.split('/').filter(Boolean);
            st = {
              cmd: argv.join(' ').trim(),
              prog: progName(argv, comm),
              user: users.get(uid) || uid,
              unit: [...segs].reverse().find((x) => /\.(service|scope)$/.test(x)) || '',
              userUnit: segs.some((x) => /^user@\d+\.service$/.test(x)),
              tries: st ? st.tries + 1 : 0,
            };
            statics.set(key, st);
          }
          out.set(d, {
            pid: Number(d),
            ppid,
            comm,
            prog: st.prog,
            cmd: (st.cmd || `[${comm}]`).slice(0, 200),
            state: f[0],
            ticks: Number(f[11]) + Number(f[12]),
            rss: Number(f[21]) * PAGE,
            threads: Number(f[17]),
            user: st.user,
            unit: st.unit,
            userUnit: st.userUnit,
            kthread,
          });
        } catch (_) {
          /* the process exited mid-read */
        }
      }
      for (const k of statics.keys()) if (!live.has(k)) statics.delete(k);
      // Average the jiffy counters from either side of the scan so per-process deltas line up.
      const cpu1 = cpuTimes();
      return { at: performance.now(), wall: Date.now(), total: (cpu0.total + cpu1.total) / 2, idle: (cpu0.idle + cpu1.idle) / 2, procs: out };
    }
    let prevSample = null;
    let daemonCache = { at: 0, list: [] };
    const listUnits = (args) =>
      new Promise((resolve) =>
        execFile('systemctl', [...args, 'list-units', '--type=service', '--all', '--output=json', '--no-pager'], { maxBuffer: 8e6 }, (err, stdout) => {
          try {
            resolve(err ? [] : JSON.parse(stdout));
          } catch (_) {
            resolve([]);
          }
        })
      );
    // ── Who talks to whom: established socket connections, client → server ──
    const run = (cmd, args) =>
      new Promise((resolve) => execFile(cmd, args, { maxBuffer: 16e6 }, (err, stdout) => resolve(err ? '' : stdout)));
    const listSockets = async (args) => {
      try {
        return JSON.parse((await run('systemctl', [...args, 'list-sockets', '--all', '--output=json', '--no-pager'])) || '[]');
      } catch (_) {
        return [];
      }
    };
    /** A process's name in the graph: its service, or its program if it lives in a session/app scope. */
    const procNode = (p) => {
      if (!p) return null;
      if (!/\.service$/.test(p.unit) || /^user@\d+\.service$/.test(p.unit)) return p.prog;
      const unit = p.unit.replace(/\.service$/, '');
      const bus = /^dbus-:[\d.]+-(.+?)(@\d+)?$/.exec(unit); // a D-Bus–activated transient unit
      return bus ? bus[1].split('.').slice(-2).join('.') : unit;
    };
    const usersPid = (s) => {
      const m = /pid=(\d+)/.exec(s || '');
      return m ? m[1] : null;
    };
    let talkCache = { at: 0, data: null };
    async function talkGraph(procs) {
      if (talkCache.data && Date.now() - talkCache.at < 5000) return talkCache.data;
      const [unix, tcp, listen, sysSock, usrSock] = await Promise.all([
        run('ss', ['-xpnH']),
        run('ss', ['-tpnH', 'state', 'established']),
        run('ss', ['-tlpnH']),
        listSockets([]),
        listSockets(['--user']),
      ]);
      // Socket paths that systemd listens on name the service behind them, even for root daemons we can't inspect.
      const byPath = new Map();
      for (const s of [...sysSock, ...usrSock]) if (s.listen && s.activates && s.listen.startsWith('/')) byPath.set(s.listen, s.activates.replace(/\.service$/, ''));
      const nameOf = (pid, path) => procNode(pid && procs.get(pid)) || (path && byPath.get(path)) || null;

      const edges = new Map();
      let hidden = 0;
      const add = (from, to, kind) => {
        if (!from || !to) return hidden++;
        if (from === to) return;
        const k = `${from}\u0000${to}`;
        const e = edges.get(k) || { from, to, n: 0, kinds: {} };
        e.n++;
        e.kinds[kind] = (e.kinds[kind] || 0) + 1;
        edges.set(k, e);
      };

      // Unix stream sockets: the accepted end carries the listening path, so it is the server.
      const ends = new Map();
      for (const line of unix.split('\n')) {
        const f = line.trim().split(/\s+/);
        if (f.length < 8 || f[0] !== 'u_str' || f[1] !== 'ESTAB') continue;
        ends.set(f[5], { path: f[4] !== '*' ? f[4] : null, peer: f[7], pid: usersPid(f.slice(8).join(' ')) });
      }
      const seen = new Set();
      for (const [ino, a] of ends) {
        const b = ends.get(a.peer);
        if (!b || seen.has(ino)) continue;
        seen.add(ino);
        seen.add(a.peer);
        if (!a.path === !b.path) continue; // a socketpair, not a client/server connection
        const [srv, cli] = a.path ? [a, b] : [b, a];
        const kind = /\/bus(_\d+)?$|dbus/.test(srv.path) ? 'dbus' : srv.path.startsWith('/run/systemd/journal') ? 'log' : 'unix';
        add(nameOf(cli.pid, null), nameOf(srv.pid, srv.path), kind);
      }

      // Loopback TCP: the end whose port is listening is the server.
      const listening = new Set();
      for (const line of listen.split('\n')) {
        const f = line.trim().split(/\s+/);
        if (f.length >= 4) listening.add(f[3].slice(f[3].lastIndexOf(':') + 1));
      }
      const loop = (addr) => /^(127\.|\[::1\]|\[::ffff:127\.)/.test(addr);
      const tcpEnds = new Map();
      for (const line of tcp.split('\n')) {
        const f = line.trim().split(/\s+/);
        if (f.length < 4 || !loop(f[2]) || !loop(f[3])) continue;
        tcpEnds.set(`${f[2]}>${f[3]}`, { local: f[2], peer: f[3], pid: usersPid(f.slice(4).join(' ')) });
      }
      for (const a of tcpEnds.values()) {
        const port = a.local.slice(a.local.lastIndexOf(':') + 1);
        if (!listening.has(port)) continue; // count each connection once, from its server end
        const cli = tcpEnds.get(`${a.peer}>${a.local}`);
        add(nameOf(cli && cli.pid), nameOf(a.pid), 'tcp');
      }

      const list = [...edges.values()].sort((x, y) => y.n - x.n);
      talkCache = { at: Date.now(), data: { edges: list, hidden } };
      return talkCache.data;
    }

    async function topSnapshot() {
      let a;
      let b;
      if (usagePair) [a, b] = usagePair; // the background sampler already has a fresh pair
      else {
        a = prevSample && performance.now() - prevSample.at < 10000 ? prevSample : readProcs();
        if (a !== prevSample) await new Promise((r) => setTimeout(r, 500));
        b = readProcs();
        prevSample = b;
      }
      const dTotal = Math.max(1, b.total - a.total);
      // Like top: per-process CPU is ticks over elapsed wall time. (Summed /proc/stat jiffies
      // undercount on some VMs, which would inflate every process.)
      const elapsedTicks = Math.max(1, ((b.at - a.at) / 1000) * HZ);
      const mem = Object.fromEntries(
        fs
          .readFileSync('/proc/meminfo', 'utf8')
          .split('\n')
          .filter(Boolean)
          .map((l) => {
            const [k, v] = l.split(':');
            return [k, parseInt(v, 10) * 1024];
          })
      );
      const procs = [...b.procs.values()].map((p) => {
        const old = a.procs.get(String(p.pid));
        const d = old ? Math.max(0, p.ticks - old.ticks) : 0;
        const cpu = p.cpuNs != null ? p.cpuNs : (100 * d) / elapsedTicks; // nanosecond-exact when the sampler has it
        return Object.assign(p, { cpu: Math.min(100 * NCPU, cpu), memPct: (100 * p.rss) / mem.MemTotal });
      });
      if (Date.now() - daemonCache.at > 5000) {
        const [sys, usr] = await Promise.all([listUnits([]), listUnits(['--user'])]);
        daemonCache = { at: Date.now(), list: [...sys.map((u) => Object.assign(u, { scope: 'system' })), ...usr.map((u) => Object.assign(u, { scope: 'user' }))] };
      }
      const daemons = daemonCache.list
        .filter((u) => u.active !== 'inactive' || u.sub === 'failed')
        .map((u) => {
          const mine = procs.filter((p) => p.unit === u.unit && p.userUnit === (u.scope === 'user'));
          return {
            unit: u.unit,
            name: u.unit.replace(/\.service$/, ''),
            scope: u.scope,
            active: u.active,
            sub: u.sub,
            description: u.description,
            pids: mine.length,
            cpu: mine.reduce((s, p) => s + p.cpu, 0),
            rss: mine.reduce((s, p) => s + p.rss, 0),
          };
        });
      const [l1, l5, l15] = fs.readFileSync('/proc/loadavg', 'utf8').split(' ').map(Number);
      return {
        t: b.wall,
        host,
        ncpu: NCPU,
        cpu: Math.max(0, Math.min(100, 100 * (1 - (b.idle - a.idle) / dTotal))),
        load: [l1, l5, l15],
        uptime: Number(fs.readFileSync('/proc/uptime', 'utf8').split(' ')[0]),
        mem: { total: mem.MemTotal, avail: mem.MemAvailable, swapTotal: mem.SwapTotal, swapFree: mem.SwapFree },
        tasks: procs.length,
        running: procs.filter((p) => p.state === 'R').length,
        procs: procs.map(({ ticks, ppid, cpuNs, ...p }) => p),
        daemons,
        talk: await talkGraph(b.procs),
      };
    }

    // ── Samples for the lanes ──
    // CPU comes from each thread's run time in nanoseconds (/proc/<pid>/task/<tid>/schedstat),
    // so even a 0.1 s sample is exact; /proc/<pid>/stat only counts 10 ms ticks.
    //   • Every second, a full pass reads every process and thread: that is the 1 s sample the
    //     drift detector uses, and the 30-minute history.
    //   • Every FINE seconds, a quick pass re-reads only the threads of processes that were busy
    //     in the last second and streams the result: that is what makes the lanes scroll smoothly.
    const USAGE_SEC = 1;
    const FINE = Math.min(1, Math.max(0.05, opt.sample));
    const USAGE_KEEP = Math.round(HISTORY_SEC / USAGE_SEC);
    const FINE_KEEP = Math.round(120 / FINE); // two minutes of fine samples for a newly opened page
    const usage = [];
    const fine = [];
    let usagePrev = null;
    let usagePair = null;
    const threads = new Map(); // pid → { tids, name, ns, at } for the quick pass
    let busy = [];
    // Each thread's schedstat file stays open and is re-read in place: about three times
    // cheaper than opening it again ten times a second. Closed when the thread goes away.
    const fds = new Map(); // "pid/tid" → fd
    const nsBuf = Buffer.alloc(96);
    const readNs = (pid, tids) => {
      let ns = 0;
      for (const tid of tids) {
        const key = `${pid}/${tid}`;
        let fd = fds.get(key);
        try {
          if (fd == null) {
            fd = fs.openSync(`/proc/${pid}/task/${tid}/schedstat`, 'r');
            fds.set(key, fd);
          }
          const n = fs.readSync(fd, nsBuf, 0, nsBuf.length, 0);
          const st = nsBuf.toString('latin1', 0, n);
          ns += Number(st.slice(0, st.indexOf(' ')));
        } catch (_) {
          // The thread exited.
          if (fd != null) {
            try {
              fs.closeSync(fd);
            } catch (_) {
              /* already gone */
            }
            fds.delete(key);
          }
        }
      }
      return ns;
    };
    const sweepFds = (live) => {
      for (const [key, fd] of fds) {
        if (live.has(key)) continue;
        try {
          fs.closeSync(fd);
        } catch (_) {
          /* already gone */
        }
        fds.delete(key);
      }
    };
    const nowNs = () => Number(process.hrtime.bigint());
    function sampleUsage() {
      const b = readProcs();
      const at = nowNs();
      const a = usagePrev;
      usagePrev = b;
      const groups = new Map();
      const nextBusy = [];
      const liveThreads = new Set();
      for (const p of b.procs.values()) {
        const name = p.kthread ? 'kernel' : procNode(p);
        let tids = [];
        try {
          tids = fs.readdirSync(`/proc/${p.pid}/task`);
        } catch (_) {
          continue;
        }
        for (const tid of tids) liveThreads.add(`${p.pid}/${tid}`);
        const ns = readNs(p.pid, tids);
        const prev = threads.get(p.pid);
        const old = a && a.procs.get(String(p.pid));
        let cpu = 0;
        if (prev && old && prev.name === name) {
          const byNs = (100 * Math.max(0, ns - prev.fullNs)) / (at - prev.fullAt);
          // A thread that exited takes its nanoseconds with it; the tick counter keeps them.
          const byTicks = (100 * Math.max(0, p.ticks - old.ticks)) / Math.max(1, ((b.at - a.at) / 1000) * HZ);
          cpu = byTicks - byNs > 2 ? byTicks : byNs;
        }
        p.cpuNs = cpu;
        threads.set(p.pid, { tids, name, ns, at, fullNs: ns, fullAt: at });
        if (cpu >= 0.2) nextBusy.push(p.pid);
        if (!name) continue;
        const g = groups.get(name) || [name, 0, 0, 0];
        g[1] += cpu;
        g[2] += p.rss;
        g[3]++;
        groups.set(name, g);
      }
      for (const pid of threads.keys()) if (!b.procs.has(String(pid))) threads.delete(pid);
      sweepFds(liveThreads);
      busy = nextBusy;
      if (!a) return;
      usagePair = [a, b];
      // Keep it compact: [name, %CPU, RSS MiB, processes], skipping tiny idle groups.
      const g = [...groups.values()].filter((x) => x[1] >= 0.05 || x[2] >= 8 * 2 ** 20).map(([n, c, r, k]) => [n, Math.round(c * 10) / 10, Math.round(r / 2 ** 20), k]);
      const sample = { t: b.wall, g };
      usage.push(sample);
      if (usage.length > USAGE_KEEP) usage.shift();
      for (const res of clients) send(res, 'sample', sample);
    }
    function sampleFine() {
      const groups = new Map();
      const t = Date.now();
      for (const pid of busy) {
        const th = threads.get(pid);
        if (!th || !th.name) continue;
        const ns = readNs(pid, th.tids);
        const at = nowNs();
        const cpu = (100 * Math.max(0, ns - th.ns)) / Math.max(1, at - th.at);
        th.ns = ns;
        th.at = at;
        groups.set(th.name, (groups.get(th.name) || 0) + cpu);
      }
      // [name, %CPU] for every busy group: everything else was idle for this tick.
      const tick = { t, g: [...groups.entries()].filter((x) => x[1] >= 0.05).map(([n, c]) => [n, Math.round(c * 10) / 10]) };
      fine.push(tick);
      if (fine.length > FINE_KEEP) fine.shift();
      for (const res of clients) send(res, 'tick', tick);
    }
    sampleUsage();
    setInterval(sampleUsage, USAGE_SEC * 1000);
    if (FINE < 1) setInterval(sampleFine, FINE * 1000);


    process.on('SIGINT', () => process.exit(0));
    process.on('SIGTERM', () => process.exit(0));

    // Serve the dashboard: the same index.html and driftwatch.js as the demo, flagged as live.
    const server = http.createServer((req, res) => {
      const url = req.url.split('?')[0];
      if (url === '/events') {
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' });
        send(res, 'hello', { host, interval: USAGE_SEC, fineInterval: FINE < 1 ? FINE : null, samples: usage, fine });
        clients.add(res);
        const ping = setInterval(() => res.write(': ping\n\n'), 25000);
        req.on('close', () => {
          clearInterval(ping);
          clients.delete(res);
        });
        return;
      }
      if (url === '/top') {
        topSnapshot().then(
          (snap) => {
            res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
            res.end(JSON.stringify(snap));
          },
          (err) => {
            res.writeHead(500, { 'Content-Type': 'text/plain' });
            res.end(String(err && err.message));
          }
        );
        return;
      }
      const file = { '/': 'index.html', '/index.html': 'index.html', '/driftwatch.js': 'driftwatch.js' }[url];
      if (!file) {
        res.writeHead(404, { 'Content-Type': 'text/plain' });
        return res.end('not found');
      }
      let body = fs.readFileSync(path.join(__dirname, file), 'utf8');
      if (file === 'index.html') body = body.replace('<script src="driftwatch.js">', '<script>window.DRIFTWATCH_LIVE = true;</script>\n<script src="driftwatch.js">');
      res.writeHead(200, { 'Content-Type': file.endsWith('.js') ? 'text/javascript; charset=utf-8' : 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(body);
    });
    server.on('error', (err) => {
      console.error(err.code === 'EADDRINUSE' ? `driftwatch: port ${opt.port} is busy. Try --port ${opt.port + 1}.` : `driftwatch: ${err.message}`);
      process.exit(1);
    });
    server.listen(opt.port, '127.0.0.1', () => {
      const url = `http://127.0.0.1:${opt.port}/`;
      console.log(`driftwatch: watching ${host}, streaming every ${FINE}s (drift on 1 s samples) · dashboard at ${url}  (Ctrl+C to stop)`);
      if (opt.open) spawn('xdg-open', [url], { stdio: 'ignore', detached: true }).on('error', () => {}).unref();
    });
  }

  // ════════════════════════════ Dashboard (demo or live) ════════════════════════════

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
    const bytes = (b) => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)}G` : b >= 2 ** 20 ? `${Math.round(b / 2 ** 20)}M` : `${Math.round(b / 1024)}K`);
    const mib = (m) => (Math.abs(m) >= 1024 ? `${(m / 1024).toFixed(1)}G` : `${Math.round(m)}M`);
    const dur = (sec) => {
      const d = Math.floor(sec / 86400);
      const h = Math.floor((sec % 86400) / 3600);
      const m = Math.floor((sec % 3600) / 60);
      return d ? `${d}d ${h}h` : `${h}h ${pad(m)}m`;
    };

    // Live mode: `node driftwatch.js` serves this page and streams this machine's samples.
    const LIVE = !!(root.DRIFTWATCH_LIVE && root.EventSource);
    const LEAD = 2; // minutes between switching a fault on and it starting
    const GAP = 8; // healthy minutes between repeats of a fault left switched on
    const VIEW_SEC = 600; // the demo's default: ten minutes on screen
    const STREAM_SEC = 60; // live 1-minute zoom: drawn from the 0.1 s stream, redrawn every frame
    const N_LANES = 8;

    const state = {
      interval: 1,
      samples: [],
      lanes: LIVE ? [] : SERVICES.map((s) => s.name),
      lanesAt: 0,
      analysis: new Map(),
      deps: { mi: [], edges: [] },
      depsWin: null,
      machine: LIVE ? null : createMachine(42),
      sched: {},
      timer: null,
      carry: 0,
      host: LIVE ? '' : 'demo-server',
      connected: false,
      top: { view: 'procs', sort: { procs: { k: 'cpu', dir: -1 }, daemons: { k: 'default', dir: -1 } }, kthreads: false, exited: false, filter: null, data: null, err: null, drawnAt: 0 },
      talk: { dbus: false, log: false },
      graphTab: 'talk',
      zoom: LIVE ? STREAM_SEC : VIEW_SEC, // seconds on screen in the lanes
      fine: [], // live: { t, m: Map(name → %CPU) } every fineInterval seconds
      fineInterval: null,
    };
    const streaming = () => LIVE && state.fineInterval && state.zoom === STREAM_SEC;
    const kOf = () => Number($('#k').value);
    // Local time for a real machine; the demo's clock is UTC so it reads the same everywhere.
    const hms = (t) => (LIVE ? new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }) : new Date(t).toISOString().slice(11, 19));
    const hm = (t) => hms(t).slice(0, 5);
    const lastT = () => (state.samples.length ? state.samples[state.samples.length - 1].t : 0);
    const minuteOf = (t) => Math.floor(t / (WIN_SEC * 1000));
    const simRate = () => Math.round(4 * Math.pow(30, Number($('#speed').value) / 100)); // simulated seconds per real second

    // ── Samples ──
    function addSample(s) {
      s.m = new Map(s.g.map(([n, cpu, rss, k]) => [n, { cpu, rss, k }]));
      state.samples.push(s);
      const keep = Math.round(HISTORY_SEC / state.interval);
      if (state.samples.length > keep) state.samples.splice(0, state.samples.length - keep);
    }

    // Live: whoever used the most CPU recently gets a lane; membership changes at most every 10 s.
    function chooseLanes() {
      if (!LIVE) return;
      const S = state.samples;
      if (!S.length || (state.lanes.length && lastT() - state.lanesAt < 10000)) return;
      const recent = S.slice(-Math.round(120 / state.interval));
      const score = new Map();
      for (const s of recent) for (const [n, v] of s.m) score.set(n, (score.get(n) || 0) + v.cpu + v.rss / 2000);
      const pick = [...score.entries()].sort((a, b) => b[1] - a[1]).slice(0, N_LANES).map((x) => x[0]);
      // Keep existing lanes in place; replace only those that dropped out.
      const kept = state.lanes.filter((n) => pick.includes(n));
      state.lanes = kept.concat(pick.filter((n) => !kept.includes(n)));
      state.lanesAt = lastT();
    }

    function analyze() {
      chooseLanes();
      const o = { k: kOf(), interval: state.interval };
      for (const n of state.lanes) state.analysis.set(n, analyzeLane(n, state.samples, o));
      for (const n of [...state.analysis.keys()]) if (!state.lanes.includes(n)) state.analysis.delete(n);
      // Transfer entropy over each lane's per-minute drift series, refreshed once a minute.
      const m = minuteOf(lastT());
      if (state.depsWin !== m) {
        state.depsWin = m;
        const series = state.lanes.map((n) => {
          const a = state.analysis.get(n);
          return { name: n, series: a.wins.filter((w) => w.complete && w.jsdC != null).map((w) => (w.drift ? 1 : 0)) };
        });
        const len = Math.min(...series.map((x) => x.series.length));
        state.deps = len >= 8 ? dependencies(series.map((x) => ({ name: x.name, series: x.series.slice(-len) }))) : { mi: [], edges: [] };
      }
    }

    // ── Demo: the simulated server and its fault schedule ──
    const nowMin = () => Math.floor(state.machine.i / WIN_SEC);
    function scheduleFault(id) {
      const start = nowMin() + LEAD;
      state.sched[id] = { start, end: start + FAULTS[id].duration };
    }
    function stepMachine() {
      const w = nowMin();
      const active = new Set(Object.keys(state.sched).filter((id) => w >= state.sched[id].start && w < state.sched[id].end));
      addSample(state.machine.step(active));
      for (const id in state.sched) {
        const s = state.sched[id];
        if (w + 1 >= s.end && state.machine.i % WIN_SEC === 0) {
          s.start = s.end + GAP;
          s.end = s.start + FAULTS[id].duration;
        }
      }
    }
    function start() {
      stop();
      let lastTop = 0;
      state.timer = root.setInterval(() => {
        state.carry += simRate() / 10;
        while (state.carry >= 1) {
          stepMachine();
          state.carry--;
        }
        state.top.data = state.machine.snapshot();
        render(performance.now() - lastTop > 900 ? (lastTop = performance.now(), 'all') : 'fast');
      }, 100);
      $('#play').textContent = 'Stop';
    }
    function stop() {
      if (state.timer) root.clearInterval(state.timer);
      state.timer = null;
      $('#play').textContent = 'Start';
    }

    // ── Lanes: CPU and memory per service, shaded where a minute drifted ──
    function renderLanes() {
      const host = $('#lanes');
      const S = state.samples;
      if (S.length < 3) {
        host.innerHTML = '<p class="dim">Sampling CPU and memory…</p>';
        return;
      }
      const VIEW = Math.round(state.zoom / state.interval);
      doc.querySelectorAll('#lane-zoom button').forEach((b) => b.classList.toggle('on', Number(b.dataset.zoom) === state.zoom));
      const stream = streaming();
      const view = S.slice(-VIEW);
      const off = S.length - view.length;
      const W = 720;
      const H = 46;
      const bw = W / VIEW;
      const x0 = (VIEW - view.length) * bw;
      host.innerHTML = state.lanes
        .map((name) => {
          const L = state.analysis.get(name);
          if (!L) return '';
          const cpu = L.cpu.slice(off);
          const rss = L.rss.slice(off);
          const peak = Math.max(100, ...cpu);
          const yOf = (c) => (c > 0 ? H - Math.max(1, Math.sqrt(c / peak) * (H - 4)) : H);
          const driftAt = new Uint8Array(S.length);
          for (const w of L.wins) if (w.drift) driftAt.fill(1, w.start, w.end);
          let svg = '';
          // Ground truth (demo): the seconds a fault was actually affecting this service.
          if (!LIVE) {
            for (let i = 0; i < view.length; ) {
              if (!(view[i].truth || []).includes(name)) {
                i++;
                continue;
              }
              let j = i;
              while (j < view.length && (view[j].truth || []).includes(name)) j++;
              svg += `<rect x="${(x0 + i * bw).toFixed(1)}" width="${((j - i) * bw).toFixed(1)}" y="0" height="${H}" class="truth-zone"/>`;
              i = j;
            }
          }
          // One filled area per run of normal / drifting seconds: hundreds of samples, a handful of paths.
          for (let i = 0; i < cpu.length; ) {
            const hot = driftAt[off + i];
            let j = i;
            let d = `M${(x0 + i * bw).toFixed(1)},${H}`;
            while (j < cpu.length && driftAt[off + j] === hot) {
              const y = yOf(cpu[j]).toFixed(1);
              d += `L${(x0 + j * bw).toFixed(1)},${y}L${(x0 + (j + 1) * bw).toFixed(1)},${y}`;
              j++;
            }
            d += `L${(x0 + j * bw).toFixed(1)},${H}Z`;
            svg += `<path d="${d}" class="bar${hot ? ' drift' : ''}"/>`;
            i = j;
          }
          for (const w of L.wins) if (w.start > off) svg += `<line x1="${(x0 + (w.start - off) * bw).toFixed(1)}" x2="${(x0 + (w.start - off) * bw).toFixed(1)}" y1="0" y2="${H}" class="win-tick"/>`;
          const mem = rss.filter((r) => r != null);
          const lo = Math.min(...mem);
          const hi = Math.max(...mem);
          const step = Math.max(1, Math.floor(rss.length / 240));
          const pts = rss
            .map((r, i) => (r == null || (i % step && i !== rss.length - 1) ? null : `${(x0 + i * bw + bw / 2).toFixed(1)},${(hi === lo ? H * 0.35 : 4 + (1 - (r - lo) / (hi - lo)) * (H * 0.6)).toFixed(1)}`))
            .filter(Boolean)
            .join(' ');
          if (pts) svg += `<polyline class="mem-line" points="${pts}"/>`;
          const lastCpu = cpu[cpu.length - 1];
          const lastRss = mem.length ? mem[mem.length - 1] : 0;
          const dMem = mem.length > 1 ? lastRss - mem[0] : 0;
          const m = L.model;
          const now = L.now;
          const minutesNeeded = Math.max(0, 6 - L.wins.length);
          const sub = m ? `H₀ ${fmt(m.H)} / ${fmt(m.maxH, 1)} bits` : `learning: ~${minutesNeeded || 1} min`;
          const states = m ? `<div class="usage-states" title="Usual CPU states: ${CPU_ALPHA.map((a, i) => `${a} ${(100 * m.mix[i]).toFixed(0)}%`).join(', ')}">${m.mix.map((p, i) => (p > 0 ? `<i class="cs-${i}" style="width:${(100 * p).toFixed(1)}%"></i>` : '')).join('')}</div>` : '';
          const avg = mean(cpu);
          const title = `${name}: ${view.length} samples every ${state.interval}s since ${hms(view[0].t)}\nCPU now ${lastCpu.toFixed(1)}%, mean ${avg.toFixed(1)}%, peak ${Math.max(...cpu).toFixed(1)}% (square-root scale)\nmemory ${mib(lo)}–${mib(hi)}; thin lines mark the one-minute drift windows`;
          const nowTitle = m && now && now.jsdC != null ? `This minute vs the rest of the last 30 min:\nCPU states JSD ${fmt(now.jsdC, 3)} (alarm ${m ? fmt(m.floorC.threshold, 3) : '—'})\nmemory trend JSD ${fmt(now.jsdM, 3)} (alarm ${m ? fmt(m.floorM.threshold, 3) : '—'})` : '';
          return `<div class="lane${state.top.filter === name ? ' picked' : ''}">
            <div class="lane-name" data-name="${esc(name)}" title="${esc(name)}: click to show its processes"><b>${esc(name.length > 16 ? name.slice(0, 15) + '…' : name)}</b><span>${sub}</span>${states}</div>
            <div class="lane-chart"${stream ? ` data-lane="${esc(name)}"` : ''} title="${esc(stream ? `${name}: %CPU every ${state.fineInterval}s over the last minute (square-root scale); red where a minute drifted` : title)}"><svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" class="spark">${stream ? streamSvg(name, L, streamNow()) : svg}</svg></div>
            <div class="lane-stats" title="${esc(nowTitle)}">
              <span class="${lastCpu >= 100 ? 'hot' : ''}"${stream ? ` data-cpu="${esc(name)}"` : ''}>CPU ${(stream ? fineCpu(name) : lastCpu).toFixed(1)}%</span>
              <span>RES ${mib(lastRss)}</span>
              <span class="${now && now.driftM ? 'hot' : ''}">${dMem >= 0 ? '+' : '−'}${mib(Math.abs(dMem))}</span>
              <span class="${now && now.drift ? 'hot' : ''}">${m && now && now.jsdC != null ? `JSD ${fmt(Math.max(now.jsdC, now.jsdM), 3)}` : 'JSD —'}</span>
            </div>
          </div>`;
        })
        .join('');
      $('#cpu-legend').textContent = stream ? `%CPU every ${state.fineInterval}s` : '%CPU each second';
      $('#lanes-note').textContent = `${state.lanes.length} services · ${stream ? `streaming every ${state.fineInterval}s · drift scored on ` : ''}${state.interval}s samples · ${S.length * state.interval < 120 ? `${S.length * state.interval}s` : `${Math.round((S.length * state.interval) / 60)} min`} of history`;
    }

    // ── Live 1-minute zoom: the 0.1 s stream, placed by timestamp so it glides ──
    // Drawn a few ticks behind real time, so the right edge is never waiting for data.
    const streamNow = () => Date.now() - Math.round(2500 * (state.fineInterval || 0.1));
    function fineCpu(name) {
      // The figure beside the lane: the last half second, so it can be read.
      const F = state.fine;
      const n = Math.max(1, Math.round(0.5 / (state.fineInterval || 1)));
      let sum = 0;
      let k = 0;
      for (let i = F.length - 1; i >= 0 && k < n; i--, k++) sum += F[i].m.get(name) || 0;
      return k ? sum / k : 0;
    }
    function streamSvg(name, L, now) {
      const W = 720;
      const H = 46;
      const span = STREAM_SEC * 1000;
      const t0 = now - span;
      const dt = state.fineInterval * 1000;
      const xOf = (t) => (((t - t0) / span) * W).toFixed(1);
      const F = state.fine;
      let i0 = F.length;
      while (i0 > 0 && F[i0 - 1].t > t0) i0--;
      const ticks = [];
      for (let i = Math.max(0, i0 - 1); i < F.length && F[i].t <= now + dt; i++) ticks.push([F[i].t, F[i].m.get(name) || 0]);
      let peak = 100;
      for (const [, c] of ticks) if (c > peak) peak = c;
      const yOf = (c) => (c > 0 ? H - Math.max(1, Math.sqrt(c / peak) * (H - 4)) : H).toFixed(1);
      const drifting = L.wins.filter((w) => w.drift && w.t + WIN_SEC * 1000 > t0);
      const hotAt = (t) => drifting.some((w) => t > w.t && t <= w.t + WIN_SEC * 1000);
      let svg = '';
      // Each tick covers the 0.1 s that ends at its timestamp; one path per run of normal / drifting ticks.
      for (let i = 0; i < ticks.length; ) {
        const hot = hotAt(ticks[i][0]);
        let d = `M${xOf(ticks[i][0] - dt)},${H}`;
        let j = i;
        while (j < ticks.length && hotAt(ticks[j][0]) === hot) {
          const y = yOf(ticks[j][1]);
          d += `L${xOf(ticks[j][0] - dt)},${y}L${xOf(ticks[j][0])},${y}`;
          j++;
        }
        d += `L${xOf(ticks[j - 1][0])},${H}Z`;
        svg += `<path d="${d}" class="bar${hot ? ' drift' : ''}"/>`;
        i = j;
      }
      // Minute boundaries: where one drift window ends and the next begins.
      for (let m = Math.ceil(t0 / 60000) * 60000; m <= now; m += 60000) svg += `<line x1="${xOf(m)}" x2="${xOf(m)}" y1="0" y2="${H}" class="win-tick"/>`;
      // Memory from the 1 s samples.
      const S = state.samples;
      const pts = [];
      for (let i = S.length - 1; i >= 0 && S[i].t > t0 - 1000; i--) if (L.rss[i] != null) pts.unshift([S[i].t, L.rss[i]]);
      if (pts.length > 1) {
        let lo = Infinity;
        let hi = -Infinity;
        for (const [, r] of pts) (lo = Math.min(lo, r)), (hi = Math.max(hi, r));
        svg += `<polyline class="mem-line" points="${pts.map(([t, r]) => `${xOf(Math.min(t, now))},${(hi === lo ? H * 0.35 : 4 + (1 - (r - lo) / (hi - lo)) * (H * 0.6)).toFixed(1)}`).join(' ')}"/>`;
      }
      return svg;
    }
    function animateStream() {
      let last = 0;
      let lastStat = 0;
      const frame = (ts) => {
        root.requestAnimationFrame(frame);
        if (!streaming() || ts - last < 30) return; // about 30 frames a second is plenty
        last = ts;
        const now = streamNow();
        for (const el of doc.querySelectorAll('.lane-chart[data-lane]')) {
          const L = state.analysis.get(el.dataset.lane);
          if (L) el.firstElementChild.innerHTML = streamSvg(el.dataset.lane, L, now);
        }
        if (ts - lastStat > 250) {
          lastStat = ts;
          for (const el of doc.querySelectorAll('[data-cpu]')) {
            const c = fineCpu(el.dataset.cpu);
            el.textContent = `CPU ${c.toFixed(1)}%`;
            el.classList.toggle('hot', c >= 100);
          }
        }
      };
      root.requestAnimationFrame(frame);
    }

    // ── Status line: fault countdown (demo) or connection (live) ──
    const mmss = (sec) => `${pad(Math.floor(sec / 60))}:${pad(Math.floor(sec % 60))}`;
    function renderStatus() {
      const parts = [];
      if (LIVE) {
        parts.push(state.connected ? `<span>● Live · Hostname: <b>${esc(state.host)}</b> · sampling every ${state.interval}s</span>` : '<span class="cd-live">● Disconnected from driftwatch: retrying…</span>');
      } else {
        const sec = state.machine.i;
        const ids = Object.keys(state.sched).sort((a, b) => state.sched[a].start - state.sched[b].start);
        for (const id of ids) {
          const s = state.sched[id];
          const f = FAULTS[id];
          const w = Math.floor(sec / WIN_SEC);
          if (w >= s.start && w < s.end) parts.push(`<span class="cd-live">● ${esc(f.name)}: active, ends in ${mmss(s.end * WIN_SEC - sec)}</span>`);
          else {
            const left = s.start * WIN_SEC - sec;
            const real = state.timer ? ` · ≈${Math.ceil(left / simRate())}s real` : '';
            parts.push(`<span class="cd-next">${esc(f.name)} in <b class="cd-num">${mmss(left)}</b> <span class="dim">(server time${real})</span></span>`);
          }
        }
        if (!ids.length) parts.push('<span class="dim">No faults injected: the server is healthy and the lanes should stay blue. Flip a switch above to inject one.</span>');
        else parts.push('<span class="dim">Faults repeat while switched on.</span>');
      }
      $('#countdown').innerHTML = parts.join('');
      const t = lastT();
      $('#clock').textContent = t ? `${hms(t)}${LIVE ? '' : ` · ${simRate()}× real time`}` : '';
      $('#meta').textContent = `${LIVE ? 'live · ' : 'demo · '}${state.lanes.length} lanes · ${state.zoom / 60}-min view · 1-min windows vs the last ${HISTORY_SEC / 60} min · alarm at median + ${kOf()}σ`;
    }

    // ── Graph panel: who talks to whom (sockets) or who drives whom (transfer entropy) ──
    function renderGraph() {
      doc.querySelectorAll('#graph-tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === state.graphTab));
      if (state.graphTab === 'talk') renderTalk();
      else renderDrives();
    }

    function laneHot(name) {
      const a = state.analysis.get(name);
      return !!(a && a.now && a.now.drift);
    }

    function renderDrives() {
      const dep = state.deps;
      const svg = $('#graph');
      svg.innerHTML = '';
      const names = state.lanes;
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
        if (m.mi < 0.05 || !pos[m.a] || !pos[m.b]) continue;
        const l = svgEl('line', { x1: pos[m.a][0], y1: pos[m.a][1], x2: pos[m.b][0], y2: pos[m.b][1], class: 'mi-edge', 'stroke-width': 1 + 10 * m.mi });
        l.appendChild(svgEl('title', {}, `I(${m.a}; ${m.b}) = ${fmt(m.mi, 3)} bits`));
        svg.appendChild(l);
      }
      for (const e of dep.edges) {
        if (!pos[e.from] || !pos[e.to]) continue;
        const [x1, y1] = pos[e.from];
        const [x2, y2] = pos[e.to];
        const L = Math.hypot(x2 - x1, y2 - y1);
        const ux = (x2 - x1) / L;
        const uy = (y2 - y1) / L;
        const mx = (x1 + x2) / 2 - uy * 18;
        const my = (y1 + y2) / 2 + ux * 18;
        const path = svgEl('path', { d: `M${x1 + ux * 30},${y1 + uy * 30} Q${mx},${my} ${x2 - ux * 32},${y2 - uy * 32}`, class: 'te-edge', 'stroke-width': 1.5 + 8 * e.te, 'marker-end': 'url(#arrow)' });
        path.appendChild(svgEl('title', {}, `T(${e.from} → ${e.to}) = ${fmt(e.te, 3)} bits, p = ${fmt(e.p, 3)}`));
        svg.appendChild(path);
      }
      for (const n of names) {
        const [x, y] = pos[n];
        const c = svgEl('circle', { cx: x, cy: y, r: 27, class: 'node' + (laneHot(n) ? ' hot' : '') });
        c.appendChild(svgEl('title', {}, n));
        svg.appendChild(c);
        svg.appendChild(svgEl('text', { x, y: y + 4, class: 'node-label' }, n.length > 9 ? n.slice(0, 8) + '…' : n));
      }
      const minutes = Math.min(...names.map((n) => (state.analysis.get(n) ? state.analysis.get(n).wins.filter((w) => w.complete).length : 0)));
      $('#edges').innerHTML =
        (dep.edges.length
          ? dep.edges.map((e) => `<li><b>${esc(e.from)} → ${esc(e.to)}</b> <span>T = ${fmt(e.te, 3)} bits</span> <span class="dim">p = ${fmt(e.p, 3)}</span></li>`).join('')
          : `<li class="dim">${minutes < 8 ? `Transfer entropy needs 8 minutes of drift history (${minutes} so far).` : 'No significant directed influence. It needs drifting minutes to learn from.'}</li>`) +
        dep.mi
          .filter((m) => m.mi >= 0.05)
          .slice(0, 4)
          .map((m) => `<li class="mi"><b>${esc(m.a)} ↔ ${esc(m.b)}</b> <span>I = ${fmt(m.mi, 3)} bits</span></li>`)
          .join('');
      doc.querySelector('.graph-head h2').textContent = 'Who drives whom';
      $('#graph-note').innerHTML = `Each service's minutes become a 0/1 series: drifting or not. Orange arrows: T(X→Y), X's past predicts Y's next minute beyond Y's own past (200 shuffled surrogates, p &lt; 0.05). Purple lines: mutual information, which says only that two services drift together. Compare with <b>Talks to</b>: calls flow client → server, trouble flows back server → client.`;
    }

    /**
     * Force-directed layout (Fruchterman–Reingold): connected endpoints pull together,
     * all of them push apart. Starts from the last positions so refreshes don't jump.
     */
    const talkPos = new Map();
    function layoutTalk(nodes, edges, W, H) {
      const X0 = 92;
      const X1 = W - 92; // room for labels on either side
      const Y0 = 18;
      const Y1 = H - 18;
      const n = nodes.length;
      const k = 0.62 * Math.sqrt(((X1 - X0) * (Y1 - Y0)) / Math.max(1, n));
      const fresh = nodes.filter((v) => !talkPos.has(v)).length;
      const P = nodes.map((v, i) => {
        const old = talkPos.get(v);
        if (old) return { x: old[0], y: old[1] };
        const a = (2 * Math.PI * i) / Math.max(1, n);
        return { x: W / 2 + 90 * Math.cos(a), y: H / 2 + 90 * Math.sin(a) };
      });
      const idx = new Map(nodes.map((v, i) => [v, i]));
      const links = new Map();
      for (const e of edges) {
        const a = idx.get(e.from);
        const b = idx.get(e.to);
        links.set(a < b ? `${a},${b}` : `${b},${a}`, [Math.min(a, b), Math.max(a, b)]);
      }
      const grav = Math.min(1, 12 / Math.max(1, n)); // dense graphs need room to spread
      const iters = fresh > n / 3 ? 300 : 30;
      let temp = fresh > n / 3 ? 40 : 4;
      for (let it = 0; it < iters; it++) {
        const D = P.map(() => ({ x: 0, y: 0 }));
        for (let i = 0; i < n; i++) {
          for (let j = i + 1; j < n; j++) {
            let dx = P[i].x - P[j].x;
            const dy = P[i].y - P[j].y;
            if (!dx && !dy) dx = 0.1 * (i - j);
            const f = (k * k) / Math.max(1, dx * dx + dy * dy);
            D[i].x += dx * f;
            D[i].y += dy * f;
            D[j].x -= dx * f;
            D[j].y -= dy * f;
          }
        }
        for (const [a, b] of links.values()) {
          const dx = P[a].x - P[b].x;
          const dy = P[a].y - P[b].y;
          const f = Math.max(1, Math.hypot(dx, dy)) / k;
          D[a].x -= dx * f;
          D[a].y -= dy * f;
          D[b].x += dx * f;
          D[b].y += dy * f;
        }
        for (let i = 0; i < n; i++) {
          D[i].x += (W / 2 - P[i].x) * 0.6 * grav; // gravity keeps separate clusters from drifting to the walls
          D[i].y += (H / 2 - P[i].y) * 0.4 * grav;
          const d = Math.hypot(D[i].x, D[i].y) || 1;
          const step = Math.min(d, temp);
          P[i].x = Math.min(X1, Math.max(X0, P[i].x + (D[i].x / d) * step));
          P[i].y = Math.min(Y1, Math.max(Y0, P[i].y + (D[i].y / d) * step));
        }
        temp = Math.max(1, temp * 0.985);
      }
      // Labels sit to the side of each node: nudge apart any two whose labels would overlap.
      const lw = (v) => 12 + 6.1 * Math.min(14, v.length);
      for (let pass = 0; pass < 80; pass++) {
        let moved = false;
        for (let i = 0; i < n; i++) {
          for (let j = i + 1; j < n; j++) {
            const a = P[i];
            const b = P[j];
            const [al, ar] = a.x >= W / 2 ? [a.x - 8, a.x + lw(nodes[i])] : [a.x - lw(nodes[i]), a.x + 8];
            const [bl, br] = b.x >= W / 2 ? [b.x - 8, b.x + lw(nodes[j])] : [b.x - lw(nodes[j]), b.x + 8];
            const dy = b.y - a.y;
            if (al < br && bl < ar && Math.abs(dy) < 14) {
              const push = (14 - Math.abs(dy)) / 2 + 0.5;
              const dir = dy >= 0 ? 1 : -1;
              a.y = Math.min(Y1, Math.max(Y0, a.y - dir * push));
              b.y = Math.min(Y1, Math.max(Y0, b.y + dir * push));
              moved = true;
            }
          }
        }
        if (!moved) break;
      }
      const pos = {};
      nodes.forEach((v, i) => {
        pos[v] = [P[i].x, P[i].y];
        talkPos.set(v, pos[v]);
      });
      return pos;
    }

    function renderTalk() {
      const svg = $('#graph');
      const d = state.top.data;
      const opt = state.talk;
      svg.innerHTML = '';
      if (!d || !d.talk) {
        $('#edges').innerHTML = '<li class="dim">Reading sockets…</li>';
        $('#graph-note').textContent = '';
        return;
      }
      const all = d.talk.edges;
      const count = (k) => all.reduce((a, e) => a + (e.kinds[k] || 0), 0);
      const kindOf = (e) => (e.kinds.dbus ? 'dbus' : e.kinds.log ? 'log' : e.kinds.tcp ? 'tcp' : 'unix');
      const shown = all.filter((e) => opt[kindOf(e)] !== false);
      const deg = new Map();
      for (const e of shown) for (const n of [e.from, e.to]) deg.set(n, (deg.get(n) || 0) + e.n);
      const keep = new Set([...deg.entries()].sort((a, b) => b[1] - a[1]).slice(0, 18).map((x) => x[0]));
      const edges = shown.filter((e) => keep.has(e.from) && keep.has(e.to));
      const nodes = [...keep];
      const W = 400;
      const H = 340;
      const pos = layoutTalk(nodes, edges, W, H);
      const hubDeg = Math.max(0, ...nodes.map((n) => deg.get(n) || 0));
      const center = nodes.find((n) => deg.get(n) === hubDeg && hubDeg >= 8 && edges.filter((e) => e.to === n).length >= 6) || null;
      const defs = svgEl('defs');
      for (const k of ['unix', 'tcp', 'dbus', 'log']) {
        const mk = svgEl('marker', { id: `ta-${k}`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, markerUnits: 'userSpaceOnUse', orient: 'auto-start-reverse' });
        mk.appendChild(svgEl('path', { d: 'M0,0 L10,5 L0,10 z', class: `talk-head talk-${k}` }));
        defs.appendChild(mk);
      }
      svg.appendChild(defs);
      const rOf = (n) => (n === center ? 20 : 4 + Math.min(6, Math.sqrt(deg.get(n) || 1) * 1.5));
      for (const e of edges) {
        const k = kindOf(e);
        const [x1, y1] = pos[e.from];
        const [x2, y2] = pos[e.to];
        const L = Math.hypot(x2 - x1, y2 - y1) || 1;
        const ux = (x2 - x1) / L;
        const uy = (y2 - y1) / L;
        const bend = edges.some((o) => o.from === e.to && o.to === e.from) ? 10 : 0;
        const mx = (x1 + x2) / 2 - uy * bend;
        const my = (y1 + y2) / 2 + ux * bend;
        const r1 = rOf(e.from) + 2;
        const r2 = rOf(e.to) + 3;
        const path = svgEl('path', { d: `M${x1 + ux * r1},${y1 + uy * r1} Q${mx},${my} ${x2 - ux * r2},${y2 - uy * r2}`, class: `talk-edge talk-${k}`, 'stroke-width': (1 + Math.log2(e.n) * 1.2).toFixed(2), 'marker-end': `url(#ta-${k})` });
        path.appendChild(svgEl('title', {}, `${e.from} → ${e.to}: ${Object.entries(e.kinds).map(([k2, v]) => `${v} ${k2}`).join(', ')} connection${e.n === 1 ? '' : 's'}`));
        svg.appendChild(path);
      }
      const failed = new Set(d.daemons.filter((x) => x.sub === 'failed').map((x) => x.name));
      for (const n of nodes) {
        const [x, y] = pos[n];
        const r = rOf(n);
        const lane = state.lanes.includes(n);
        const g = svgEl('g', { class: 'talk-node', 'data-name': n });
        g.appendChild(svgEl('circle', { cx: x, cy: y, r, class: 'node' + (laneHot(n) || failed.has(n) ? ' hot' : '') + (lane ? ' tracked' : '') }));
        const label = n.length > 14 ? n.slice(0, 13) + '…' : n;
        if (n === center) g.appendChild(svgEl('text', { x, y: y + 4, class: 'node-label' }, label.length > 9 ? label.slice(0, 8) + '…' : label));
        else {
          const right = x >= W / 2;
          g.appendChild(svgEl('text', { x: x + (right ? r + 4 : -r - 4), y: y + 3.5, class: 'talk-label', 'text-anchor': right ? 'start' : 'end' }, label));
        }
        g.appendChild(svgEl('title', {}, `${n}: ${deg.get(n) || 0} connection${deg.get(n) === 1 ? '' : 's'} shown · click to show its processes`));
        svg.appendChild(g);
      }
      if (!edges.length) svg.appendChild(svgEl('text', { x: W / 2, y: H / 2, class: 'talk-label', 'text-anchor': 'middle' }, 'No direct connections: switch on D-Bus or logging below'));
      const direct = edges.filter((e) => !e.kinds.dbus && !e.kinds.log).slice(0, 6);
      $('#edges').innerHTML =
        `<li class="talk-opts"><label><input type="checkbox" data-talk="dbus" ${opt.dbus ? 'checked' : ''}> D-Bus <span class="dim">(${count('dbus')})</span></label>
          <label><input type="checkbox" data-talk="log" ${opt.log ? 'checked' : ''}> logging to journald <span class="dim">(${count('log')})</span></label>
          <span class="dim">direct: ${count('unix')} unix · ${count('tcp')} tcp</span></li>` +
        direct.map((e) => `<li><b>${esc(e.from)} → ${esc(e.to)}</b> <span>${Object.entries(e.kinds).map(([k, v]) => `${v} ${k}`).join(', ')}</span></li>`).join('');
      doc.querySelector('.graph-head h2').textContent = 'Who talks to whom';
      $('#graph-note').innerHTML = `Established connections right now, client → server, thicker for more: <span class="talk-unix">unix socket</span>, <span class="talk-tcp">loopback TCP</span>, <span class="talk-dbus">D-Bus</span>, <span class="talk-log">journald</span>. Outlined nodes have a lane; red ones are drifting or failed. ${d.talk.hidden ? `${d.talk.hidden} connections to root-owned processes can't be attributed without root and are left out. ` : ''}Showing the ${nodes.length} busiest of ${deg.size} endpoints.`;
    }

    // ── top: processes and daemons ──
    function renderTop() {
      const t = state.top;
      const d = t.data;
      const host = $('#top-view');
      if (!d) {
        host.innerHTML = `<p class="dim">${t.err ? `Can't reach driftwatch: ${esc(t.err)}` : 'Sampling processes…'}</p>`;
        return;
      }
      const usedMem = d.mem.total - d.mem.avail;
      const swapUsed = d.mem.swapTotal - d.mem.swapFree;
      const sum = `<div class="top-sum">
        <span>Hostname: <b>${esc(d.host)}</b> · up ${dur(d.uptime)}</span>
        <span>load <b>${d.load.map((x) => x.toFixed(2)).join(' ')}</b> <span class="dim">(${d.ncpu} CPUs)</span></span>
        <span>CPU <span class="meter"><i style="width:${Math.min(100, d.cpu).toFixed(1)}%"></i></span> <b>${d.cpu.toFixed(1)}%</b></span>
        <span>Mem <span class="meter"><i style="width:${((100 * usedMem) / d.mem.total).toFixed(1)}%"></i></span> <b>${bytes(usedMem)}</b> / ${bytes(d.mem.total)}</span>
        ${d.mem.swapTotal ? `<span>Swap <b>${bytes(swapUsed)}</b> / ${bytes(d.mem.swapTotal)}</span>` : ''}
        <span>tasks <b>${d.tasks}</b>, ${d.running} running</span>
        ${t.err ? `<span class="hot">stale: ${esc(t.err)}</span>` : ''}
      </div>`;
      const failed = d.daemons.filter((x) => x.sub === 'failed').length;
      const groupOf = (p) => (p.kthread ? 'kernel' : p.prog);
      const filterChip = t.filter ? `<button class="chip" data-clear="1" title="Show every process">${esc(t.filter)} ✕</button>` : '';
      const bar = `<div class="top-bar">
        <div class="tabs"><button data-view="procs" class="${t.view === 'procs' ? 'on' : ''}">Processes</button><button data-view="daemons" class="${t.view === 'daemons' ? 'on' : ''}">Daemons${failed ? ` · <span class="hot">${failed} failed</span>` : ''}</button></div>
        ${filterChip}
        ${t.view === 'procs' ? `<label><input type="checkbox" data-opt="kthreads" ${t.kthreads ? 'checked' : ''}> kernel threads</label>` : `<label><input type="checkbox" data-opt="exited" ${t.exited ? 'checked' : ''}> include finished one-shots</label>`}
        <span class="dim">click a column to sort · click a lane or graph node to filter</span>
      </div>`;
      const so = t.sort[t.view];
      const th = (k, label, title = '') => `<th data-k="${k}" class="${so.k === k ? 'sorted' : ''}${/^(user|state|unit|cmd|scope|sub|default|description)$/.test(k) ? ' l' : ''}" title="${esc(title)}">${label}${so.k === k ? (so.dir < 0 ? ' ▾' : ' ▴') : ''}</th>`;
      const cmp = (k) => (a, b) => {
        const x = a[k];
        const y = b[k];
        return (typeof x === 'string' ? x.localeCompare(y) : x - y) * so.dir;
      };
      const cpuCell = (c) => `<span class="cpu-cell"><i style="width:${Math.min(60, c * 0.6).toFixed(0)}px"></i>${c.toFixed(1)}</span>`;
      const laneStatus = (name) => {
        const a = state.analysis.get(name);
        if (!a) return '<span class="dim">—</span>';
        if (!a.model) return '<span class="pill">learning</span>';
        return a.now && a.now.drift ? '<span class="pill drift">drifting</span>' : '<span class="pill ok">normal</span>';
      };
      let table;
      if (t.view === 'procs') {
        const rows = d.procs
          .filter((p) => (t.kthreads || !p.kthread || t.filter === 'kernel') && (!t.filter || groupOf(p) === t.filter || p.unit.replace(/\.service$/, '') === t.filter))
          .sort(so.k === 'cpu' ? (a, b) => (b.cpu - a.cpu || b.rss - a.rss) * -so.dir : cmp(so.k))
          .slice(0, 80);
        table = `<table class="top-table"><tr>${th('pid', 'PID')}${th('user', 'USER')}${th('cpu', '%CPU', '100% = one core')}${th('memPct', '%MEM')}${th('rss', 'RES', 'resident memory')}${th('state', 'S', 'R running · S sleeping · D disk wait · Z zombie')}${th('threads', 'THR')}${th('unit', 'UNIT', 'systemd unit (cgroup)')}${th('cmd', 'COMMAND')}</tr>${rows
          .map((p) => `<tr class="${p.cpu >= 50 ? 'busy' : ''}"><td>${p.pid}</td><td class="l">${esc(p.user)}</td><td>${cpuCell(p.cpu)}</td><td>${p.memPct.toFixed(1)}</td><td>${bytes(p.rss)}</td><td class="l">${esc(p.state)}</td><td>${p.threads}</td><td class="l unit" title="${esc(p.unit)}">${esc(p.unit.replace(/\.service$/, ''))}</td><td class="cmd" title="${esc(p.cmd)}">${esc(p.cmd)}</td></tr>`)
          .join('')}</table>`;
        if (!rows.length) table += `<p class="dim" style="padding:8px 10px;margin:0">No processes match ${esc(t.filter)} right now.</p>`;
      } else {
        const rank = (x) => (x.sub === 'failed' ? 0 : x.sub === 'running' ? 1 : 2);
        const rows = d.daemons.filter((x) => (t.exited || x.sub !== 'exited') && (!t.filter || x.name === t.filter)).sort(so.k === 'default' ? (a, b) => rank(a) - rank(b) || b.cpu - a.cpu || b.rss - a.rss : cmp(so.k));
        table = `<table class="top-table"><tr>${th('name', 'DAEMON')}${th('scope', 'SCOPE', 'system service, or one of your user services')}${th('sub', 'STATE')}${th('pids', 'PIDS')}${th('cpu', '%CPU', '100% = one core')}${th('rss', 'RES')}${th('default', 'DRIFT', 'whether this daemon has a lane, and its state this minute')}${th('description', 'DESCRIPTION')}</tr>${rows
          .map((x) => `<tr class="${x.sub === 'failed' ? 'failed' : x.cpu >= 50 ? 'busy' : ''}"><td>${esc(x.name)}</td><td class="l">${x.scope}</td><td class="l">${esc(x.active)}/${esc(x.sub)}</td><td>${x.pids || ''}</td><td>${x.pids ? cpuCell(x.cpu) : ''}</td><td>${x.pids ? bytes(x.rss) : ''}</td><td class="l">${laneStatus(x.name)}</td><td class="cmd">${esc(x.description || '')}</td></tr>`)
          .join('')}</table>`;
      }
      const old = host.querySelector('.top-scroll');
      const scroll = old ? old.scrollTop : 0;
      host.innerHTML = sum + bar + `<div class="top-scroll">${table}</div>`;
      host.querySelector('.top-scroll').scrollTop = scroll;
      t.drawnAt = performance.now();
    }

    // ── Alerts: drifting episodes in the last half hour ──
    function renderAlerts() {
      const lanes = state.lanes.map((n) => state.analysis.get(n)).filter((a) => a && a.model);
      if (!lanes.length) {
        $('#alert-count').textContent = 0;
        $('#alerts').innerHTML = '<li class="dim">Learning each service\'s usual behaviour (5 minutes)…</li>';
        return;
      }
      const nowMinute = minuteOf(lastT());
      const all = lanes.flatMap((L) => findEpisodes(L).map((e) => Object.assign(e, { L })));
      all.sort((a, b) => b.end.id - a.end.id || b.start.id - a.start.id);
      $('#alert-count').textContent = all.length;
      $('#alerts').innerHTML = all.length
        ? all
            .slice(0, 14)
            .map((e) => {
              const m = e.L.model;
              const why = [];
              if (e.cpu) {
                why.push(`CPU-state JSD peak ${fmt(e.peak.jsdC, 3)} (×${fmt(e.peak.jsdC / m.floorC.threshold, 1)} its noise floor)`);
                why.push(`cross-entropy ${fmt(e.meanCross)} vs H₀ ${fmt(m.H)} bits/s → ${fmt(Math.max(0, e.meanCross - m.H))} bits of surprise per second`);
                why.push(`mean CPU ${fmt(e.meanCpu, 1)}% vs usual ${fmt(m.meanCpu, 1)}%`);
              }
              if (e.mem) why.push(`memory trend drifted: ${e.memDelta >= 0 ? '+' : '−'}${mib(Math.abs(e.memDelta))} over the episode`);
              const ongoing = e.end.id >= nowMinute;
              const mins = e.end.id - e.start.id + 1;
              return `<li class="${ongoing ? 'ongoing' : ''}">
                <div class="alert-head"><b>${esc(e.service)}</b><span>${hm(e.start.t)}–${ongoing ? 'now' : hm(e.end.t + WIN_SEC * 1000)} · ${mins} min</span></div>
                <div class="alert-why">${why.map(esc).join('<br>')}</div>
                ${e.top ? `<div class="alert-msg" title="The most surprising second: highest self-information under the usual CPU states"><span class="bits">${fmt(e.top.bits, 1)} bits</span> <code>${hms(e.top.t)} ${esc(e.top.state)} at ${fmt(e.top.cpu, 1)}% CPU</code></div>` : ''}
              </li>`;
            })
            .join('')
        : `<li class="dim">No drift in the last ${HISTORY_SEC / 60} minutes.${LIVE ? ' Every service is behaving the way it has been.' : ' Inject a fault above to see the detectors work.'}</li>`;
    }

    function renderBaseline() {
      const rows = state.lanes.map((n) => [n, state.analysis.get(n)]).filter(([, a]) => a && a.model);
      if (!rows.length) {
        $('#baseline').innerHTML = '<tr><td class="dim">Learning…</td></tr>';
        return;
      }
      $('#baseline').innerHTML =
        `<tr><th>service</th><th title="mean %CPU over the history">CPU</th><th>RES</th><th title="entropy of the CPU-state mix">H₀ (bits)</th><th title="H₀ / log₂ 5">efficiency</th><th title="entropy of the memory trend">H mem</th>${CPU_ALPHA.map((s) => `<th title="self-information of one ${s} second">I(${s})</th>`).join('')}</tr>` +
        rows
          .map(([n, a]) => {
            const m = a.model;
            return `<tr><td><b>${esc(n)}</b></td><td>${fmt(m.meanCpu, 1)}%</td><td>${mib(m.meanRss || 0)}</td><td>${fmt(m.H)}</td><td>${fmt((100 * m.H) / m.maxH, 0)}%</td><td>${fmt(m.memH)}</td>${CPU_ALPHA.map((s) => `<td class="${m.surprisal[s] > 8 ? 'dim' : ''}">${fmt(m.surprisal[s], 1)}</td>`).join('')}</tr>`;
          })
          .join('');
    }

    // fast: lanes and status only (every 100 ms in the demo); all: everything.
    function render(what = 'all') {
      analyze();
      renderLanes();
      renderStatus();
      if (what === 'fast') return;
      renderTop();
      renderGraph();
      renderAlerts();
      renderBaseline();
    }

    // ── Wiring ──
    function pick(name) {
      state.top.filter = state.top.filter === name ? null : name;
      renderTop();
      renderLanes();
      $('#top-panel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
    $('#lanes').addEventListener('click', (ev) => {
      const el = ev.target.closest('.lane-name[data-name]');
      if (el) pick(el.dataset.name);
    });
    $('#graph').addEventListener('click', (ev) => {
      const g = ev.target.closest('.talk-node');
      if (g) pick(g.dataset.name);
    });
    $('#lane-zoom').addEventListener('click', (ev) => {
      const b = ev.target.closest('button');
      if (!b) return;
      state.zoom = Number(b.dataset.zoom);
      render('fast');
    });
    $('#graph-tabs').addEventListener('click', (ev) => {
      const b = ev.target.closest('button[data-tab]');
      if (!b) return;
      state.graphTab = b.dataset.tab;
      renderGraph();
    });
    $('#edges').addEventListener('change', (ev) => {
      const k = ev.target.dataset.talk;
      if (!k) return;
      state.talk[k] = ev.target.checked;
      renderGraph();
    });
    $('#top-view').addEventListener('click', (ev) => {
      const t = state.top;
      const view = ev.target.closest('[data-view]');
      const head = ev.target.closest('th[data-k]');
      if (ev.target.closest('[data-clear]')) t.filter = null;
      else if (view) t.view = view.dataset.view;
      else if (head) {
        const so = t.sort[t.view];
        if (so.k === head.dataset.k) so.dir = -so.dir;
        else Object.assign(so, { k: head.dataset.k, dir: /^(cpu|memPct|rss|threads|pids|default)$/.test(head.dataset.k) ? -1 : 1 });
      } else return;
      renderTop();
      renderLanes();
    });
    $('#top-view').addEventListener('change', (ev) => {
      const opt = ev.target.dataset.opt;
      if (!opt) return;
      state.top[opt] = ev.target.checked;
      renderTop();
    });
    $('#k').addEventListener('input', () => ($('#k-val').textContent = $('#k').value));
    $('#k').addEventListener('change', () => {
      state.depsWin = null;
      render();
    });

    if (LIVE) return connectLive();

    // ── Demo ──
    $('#play').addEventListener('click', () => (state.timer ? stop() : start()));
    $('#step').addEventListener('click', () => {
      stop();
      for (let i = 0; i < WIN_SEC; i++) stepMachine();
      state.top.data = state.machine.snapshot();
      render();
    });
    $('#speed').addEventListener('input', () => renderStatus());
    doc.querySelectorAll('[name=fault]').forEach((x) =>
      x.addEventListener('change', () => {
        if (x.checked) scheduleFault(x.value);
        else delete state.sched[x.value];
        renderStatus();
      })
    );
    // The server was already running before you arrived: 20 healthy minutes of history up front.
    for (let i = 0; i < 20 * WIN_SEC; i++) stepMachine();
    state.top.data = state.machine.snapshot();
    render();
    start();

    // ── Live: history and 1 s samples over Server-Sent Events, top snapshots by polling ──
    function connectLive() {
      for (const el of [$('#play'), $('#step'), $('#speed').closest('label')]) el.style.display = 'none';
      doc.querySelector('[name=fault]').closest('.controls').style.display = 'none';
      const fault = doc.querySelector('.legend .zone[style*="ffb454"]');
      if (fault) fault.parentElement.style.display = 'none';
      let started = false;
      let dirty = false;
      const es = new root.EventSource('events');
      es.addEventListener('hello', (ev) => {
        if (started) return root.location.reload(); // the server restarted: start over from its history
        started = true;
        const h = JSON.parse(ev.data);
        Object.assign(state, { host: h.host, connected: true, interval: h.interval, fineInterval: h.fineInterval || null });
        if (!state.fineInterval && state.zoom === STREAM_SEC) state.zoom = VIEW_SEC; // started with --sample 1: no stream
        for (const k of h.fine || []) addTick(k);
        doc.querySelector('.disclaimer').innerHTML = `<b>Live · Hostname: ${esc(h.host)}.</b> Sampling this machine's processes every ${h.fineInterval || h.interval}s. Nothing leaves this computer.`;
        doc.querySelector('footer').firstChild.textContent = 'Driftwatch · live from this machine · ';
        for (const s of h.samples) addSample(s);
        render();
      });
      function addTick(k) {
        k.m = new Map(k.g);
        state.fine.push(k);
        let drop = 0;
        while (drop < state.fine.length && state.fine[drop].t < k.t - (STREAM_SEC + 10) * 1000) drop++;
        if (drop) state.fine.splice(0, drop);
      }
      es.addEventListener('tick', (ev) => addTick(JSON.parse(ev.data)));
      animateStream();
      es.addEventListener('sample', (ev) => {
        addSample(JSON.parse(ev.data));
        dirty = true;
      });
      es.addEventListener('open', () => (state.connected = true));
      es.addEventListener('error', () => {
        state.connected = false;
        renderStatus();
      });
      // Draw at most once a second, and not at all while the tab is hidden.
      root.setInterval(() => {
        if (dirty && !doc.hidden) {
          dirty = false;
          render('fast');
          if (performance.now() - state.top.drawnAt > 1900) {
            renderAlerts();
            renderBaseline();
          }
        }
      }, 1000);
      async function poll() {
        if (doc.hidden) return;
        try {
          const r = await root.fetch('top', { cache: 'no-store' });
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          state.top.data = await r.json();
          state.top.err = null;
        } catch (err) {
          state.top.err = err.message;
        }
        renderTop();
        renderGraph();
      }
      poll();
      root.setInterval(poll, 2000);
      renderStatus();
    }
  }

  // ════════════════════════════ Exports / boot ════════════════════════════

  if (typeof module === 'object' && module.exports) {
    module.exports = Driftwatch;
    if (typeof require === 'function' && require.main === module) runServer();
  } else {
    root.Driftwatch = Driftwatch;
    if (root.document) {
      const boot = () => root.document.getElementById('app') && mountDashboard(root.document);
      if (root.document.readyState === 'loading') root.document.addEventListener('DOMContentLoaded', boot);
      else boot();
    }
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
