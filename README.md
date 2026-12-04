# Driftwatch

### ▶ [Live demo: otisranson.github.io/Driftwatch](https://otisranson.github.io/Driftwatch/)

**Information theory, applied to `top`.**

![Driftwatch live on a Linux desktop: eight service lanes streaming CPU every 0.1 s, and the socket graph of who talks to whom](docs/live.gif)

*Recorded live on a Linux VM: the 1-minute view streaming every 0.1 s. The chrome lane is the headless browser that made the recording.*

> **The demo is simulated.** The server, processes, connections and faults on the demo page are made up. Run `node driftwatch.js --open` to watch your own Linux machine.

Driftwatch treats every service on a machine as two information sources. Each second, its CPU lands in a state (idle, light, busy, heavy, multi-core) and its memory moves (shrink, flat, grow). Driftwatch learns each service's usual mix from the last half hour, then measures, in bits, when a minute stops looking like the others, and which service's trouble spreads to which.

The demo is a simulated server (nginx, api, postgres, redis, worker, cron) that starts healthy with 20 minutes of history. Flip a switch to inject a fault: it starts after a short countdown and repeats while switched on.

| Fault | What happens | Principle that catches it |
|---|---|---|
| **Runaway query** | postgres runs away with CPU in some minutes; api and nginx back up one minute later | Jensen–Shannon drift on all three; **transfer entropy** points postgres → api / nginx, while **mutual information** only says api ↔ nginx move together |
| **Worker memory leak** | the worker's memory climbs while its CPU looks normal | The **memory-trend** source drifts ("flat" seconds become "grow" seconds); the CPU source stays quiet |
| **Cron decoy noise** | cron's CPU jumps around at random, affecting nothing | Drift is detected, but no directed edge appears: noise isn't causation |

## The dashboard

- **Drift per service:** one lane per service: CPU, a memory line, and red where a minute drifted. Zoom 1, 10 or 30 minutes; live, the 1-minute view streams every 0.1 s. In the demo, orange shading is the ground truth.
- **Who talks to whom / Who drives whom:** established socket connections (Unix, loopback TCP, D-Bus, journald), drawn client → server; or the transfer-entropy graph over each service's drifting minutes. Calls flow client → server; trouble flows back server → client.
- **top:** processes (CPU, memory, threads, systemd unit, command) and daemons (system and user services, failed ones first). Click a lane or a graph node to filter.
- **Baseline code book** and **Alerts:** what "normal" costs in bits, and each drifting episode explained, with its most surprising second.

## The principles at work

| Principle | Formula | What it shows here |
|---|---|---|
| Shannon entropy | `H(X) = −Σ p log₂ p` | How varied a service's CPU behaviour is |
| Self-information | `I(x) = −log₂ q(x)` | How surprising one second is; each alert quotes the most surprising second |
| Cross-entropy / KL | `H(p̂,q) = H(p̂) + D(p̂‖q)` | Extra bits per second when you describe this minute with the last half hour's code |
| Jensen–Shannon divergence | `½D(p‖m) + ½D(q‖m)` | Bounded drift score in [0, 1]; alarm at the median minute + kσ |
| Mutual information | `I(X;Y) = H(X)+H(Y)−H(X,Y)` | Which services drift together (no direction) |
| Transfer entropy | `T(X→Y) = H(Yₜ₊₁\|Yₜ) − H(Yₜ₊₁\|Yₜ,Xₜ)` | Which service's trouble spreads to which, tested against 200 shuffled surrogates |

## Run it

Everything lives in one zero-dependency file, [`driftwatch.js`](driftwatch.js).

**The demo:** open `index.html`, or serve the folder:

```sh
python3 -m http.server 8765   # then visit http://127.0.0.1:8765
```

**Your own machine** (Linux, Node 18+):

```sh
node driftwatch.js --open     # dashboard at http://127.0.0.1:8765
```

The banner and status line show which machine you're watching (**Live · Hostname: …**). It listens on 127.0.0.1 only; nothing leaves the machine.

| Option | Default | |
|---|---|---|
| `--open` | off | Open the dashboard in your browser |
| `--port <n>` | 8765 | Port for the dashboard |
| `--sample <sec>` | 0.1 | Stream interval for the 1-minute view; `1` turns the stream off |

## Live mode

- **Streaming lanes.** The 1-minute zoom draws CPU every 0.1 s, placed by timestamp and redrawn every frame, so it scrolls continuously instead of ticking once a second. The 10- and 30-minute zooms show the 1-second history.
- **Exact CPU at short intervals.** CPU comes from each thread's run time in nanoseconds (`/proc/<pid>/task/<tid>/schedstat`), not the 10 ms ticks `top` uses. At 0.1 s, ticks would round a process using 3% to 0%, 4% or 8%; nanoseconds read it as 3%.
- **Two passes.** Every 0.1 s only the processes that were busy in the last second are re-read and streamed. Every second a full pass reads everything; those samples feed drift scoring and the 30-minute history, so drift scores start after about 5 minutes. A process that wakes from idle joins the stream at the next full pass.
- **Services, daemons and connections.** Processes are grouped by systemd service, or by program for anything in a login session, and the busiest eight get lanes. Daemons come from `systemctl`, connections from `ss`; socket paths that systemd listens on (`systemctl list-sockets`) name root daemons an unprivileged user can't otherwise see.
- **Cost.** About 4% of one core with the stream on, about 2% with `--sample 1`.

## How it works

1. Every second, each service's CPU (summed over its processes' threads, in nanoseconds) becomes one of five states and its change in resident memory one of three.
2. Seconds are grouped into calendar minutes. Each minute's state distribution is compared with all the other minutes in the last 30 (leave-one-out, Krichevsky–Trofimov smoothed) using Jensen–Shannon divergence, separately for CPU and memory.
3. The alarm threshold is the median minute's score + k·σ, with σ from the median absolute deviation so a minority of bad minutes can't raise the bar. The current minute is judged once it is three-quarters done.
4. Each service's drifting minutes become a 0/1 series. Pairwise MI and transfer entropy over those series give the "drives" graph, with significance from shuffle surrogates.

The simulation is seeded and reproducible.

## License

MIT
