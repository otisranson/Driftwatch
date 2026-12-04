# Driftwatch

### ▶ [Live demo: otisranson.github.io/Driftwatch](https://otisranson.github.io/Driftwatch/)

**Information theory, applied to the services of a single server.**

> **Simulated data, for demonstration only.** The server, services, log lines and faults in the demo are entirely made up.

Driftwatch treats every service on a box (nginx, api, postgres, redis, worker, cron) as an information source. It learns each one's normal "code" from a baseline, then measures, in bits, when a service starts saying something different and which service's past predicts another's future.

The demo is an always-on server that starts healthy. Flip a switch to inject a fault: it starts after a short countdown and repeats while switched on. Watch the principles catch it:

| Fault | What happens | Principle that catches it |
|---|---|---|
| **DB lock contention** | postgres flickers into deadlocks; api and nginx fail one window later | Jensen–Shannon drift on all three; **transfer entropy** points postgres → api / nginx, while **mutual information** only says api ↔ nginx move together |
| **Worker retry storm** | the worker spams one identical retry line | Entropy collapses and **LZW compression** ratio plunges (repetition carries little information) |
| **Cron decoy noise** | cron's mix changes at random, affecting nothing | Drift is detected, but no directed edge appears: noise isn't causation |

## The principles at work

| Principle | Formula | What it shows here |
|---|---|---|
| Shannon entropy | `H(X) = −Σ p log₂ p` | How unpredictable a service's log-level mix is |
| Self-information | `I(x) = −log₂ q(x)` | How surprising one line is; each alert quotes the most surprising line |
| Cross-entropy / KL | `H(p̂,q) = H(p̂) + D(p̂‖q)` | Extra bits per event when you describe today with yesterday's code |
| Jensen–Shannon divergence | `½D(p‖m) + ½D(q‖m)` | Bounded drift score in [0, 1]; alarm at each service's own noise floor μ + kσ |
| Mutual information | `I(X;Y) = H(X)+H(Y)−H(X,Y)` | Which services fail together (no direction) |
| Transfer entropy | `T(X→Y) = H(Yₜ₊₁\|Yₜ) − H(Yₜ₊₁\|Yₜ,Xₜ)` | Which service drives which, tested against 200 shuffled surrogates |
| Compression ≈ Kolmogorov | `K(x) ≲ \|LZW(x)\|` | Repetitive logs compress far better: a computable proxy for complexity |

## Run it

Everything lives in one zero-dependency file, [`driftwatch.js`](driftwatch.js).

**In a browser:** open `index.html`, or serve the folder:

```sh
python3 -m http.server 8765   # then visit http://127.0.0.1:8765
```

**As a CLI** (Node 18+), on simulated data:

```sh
node driftwatch.js --seed 42
```

**On a real server**, from the systemd journal (PRIORITY → level, unit → service):

```sh
journalctl -o json --since -1h | node driftwatch.js --stdin --window 60
```

It also accepts generic JSON lines: `{"ts": "...", "service": "api", "level": "warn", "msg": "..."}`. Add `--json` for machine-readable output.

Options: `--window <sec>`, `--baseline <windows>`, `--k <σ>` (noise-floor multiplier), `--seed <n>`.

## How it works

1. Logs are bucketed into fixed windows per service; each line is reduced to its level (`debug / info / warn / err`).
2. The first windows form the **baseline** distribution `q` (Krichevsky–Trofimov smoothed, so no symbol has zero probability).
3. Each later window's distribution `p̂` is compared to `q` with JSD. The alarm threshold is that service's own baseline noise, μ + kσ.
4. Each service's drift becomes a 0/1 series. Pairwise MI and transfer entropy over those series give the dependency graph, with significance from shuffle surrogates.
5. Message text is LZW-compressed per window to track complexity independently of levels.

The simulation is seeded and reproducible, and each service draws from its own random stream, so toggling one fault never changes the others' data.

## License

MIT
