# Loaded by every Python process when scripts/fs_site is on PYTHONPATH: installs the Moshi frame-sync gate hook and
# optional GC instrumentation / tuning.
#   MOSHI_GC_LOG=<ms>   log every GC pass longer than <ms> (pid, generation, duration) to stderr
#   MOSHI_GC_FULL=0     no automatic full (gen-2) collections: per-session state grows over a session, and a gen-2
#                       pass over a large heap stalls the serving thread for 100+ ms (gens 0/1 still run)
#   MOSHI_GC_FREEZE=1   gc.freeze() once startup objects exist (after model load / warmup): moves them to the
#                       permanent generation so later gen-2 passes do not traverse the whole startup heap
import os

try:
    from moshi_neuron.serving.framesync import install_import_hook
    install_import_hook()
except Exception as _e:  # noqa: BLE001
    import sys
    sys.stderr.write(f"[MoshiFS] hook not installed: {_e}\n")

# vllm-omni >= 0.30: register the moshi_neuron pipeline / duplex plugin and the host-side fixes in EVERY process
# (vLLM spawns extra API-server workers with --api-server-count; they never run serve_launcher), as soon as the
# pipeline registry is imported.
if os.environ.get("MOSHI_OMNI032", "0") == "1":
    try:
        import importlib.abc as _iabc
        import importlib.util as _iutil
        import sys as _s

        def _moshi032():
            from moshi_neuron.serving.backports032 import apply as _a
            r = _a()
            if os.environ.get("MOSHI_BP_LOG", "1") == "1":
                _s.stderr.write(f"[moshi032] pid {os.getpid()}: {r}\n")

        class _F(_iabc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != "vllm_omni.config.pipeline_registry":
                    return None
                _s.meta_path.remove(self)
                spec = _iutil.find_spec(fullname)
                if spec is None or spec.loader is None:
                    return spec
                oe = spec.loader.exec_module

                def exec_module(module):
                    oe(module)
                    try:
                        _moshi032()
                    except Exception as e:  # noqa: BLE001
                        _s.stderr.write(f"[moshi032] apply failed: {e!r}\n")
                spec.loader.exec_module = exec_module
                return spec
        if "vllm_omni.config.pipeline_registry" in _s.modules:
            _moshi032()
        else:
            _s.meta_path.insert(0, _F())
    except Exception as _e:  # noqa: BLE001
        import sys
        sys.stderr.write(f"[moshi032] hook not installed: {_e}\n")

if os.environ.get("MOSHI_GC_LOG") or os.environ.get("MOSHI_GC_FULL") == "0" or os.environ.get("MOSHI_GC_FREEZE") == "1":
    import gc
    import sys
    import time
    if os.environ.get("MOSHI_GC_FULL") == "0":
        # a threshold2 change did not stop gen-2 passes (CPython also gates gen 2 on long_lived_pending/total);
        # disable automatic GC and collect generations 0/1 from a timer thread instead (gen 2 never runs).
        import threading
        gc.disable()

        # MOSHI_GC_FULL_PERIOD_S=<s> (default 30; 0 = never): a full collection every <s> s, in the duplex orchestrator
        # process only. Without it, every closed duplex session (a reference cycle: runner <-> context <-> channel
        # callbacks) is never freed: the orchestrator grew ~27 MB/min in a 2 h soak and slowed until delivery fell
        # behind (Task 071). The startup heap is frozen (MOSHI_GC_FREEZE), so a pass only traverses session objects.
        # TP workers and stage engine cores are unchanged (flat heaps; a pass there would stall a device step).
        _cmd = open("/proc/self/cmdline", "rb").read().decode(errors="ignore")
        # Only in the duplex orchestrator child (a multiprocessing spawn child of the API server, not a VLLM::
        # process): it owns the session runners. Checked again in the thread once the process name is set.
        _is_orch_candidate = "spawn_main" in _cmd and "VLLM::" not in _cmd
        _full_s = float(os.environ.get("MOSHI_GC_FULL_PERIOD_S", "30")) if _is_orch_candidate else 0.0
        _gc_stats = {"full_ms": 0.0, "full_n": 0}

        def _young():
            nonlocal_full = _full_s
            if nonlocal_full > 0:
                time.sleep(3)
                import multiprocessing as _mpg
                if _mpg.current_process().name != "duplex-engine":
                    nonlocal_full = 0.0
            last_full = time.monotonic()
            while True:
                time.sleep(float(os.environ.get("MOSHI_GC_PERIOD_S", "0.5")))
                if nonlocal_full > 0 and time.monotonic() - last_full >= nonlocal_full:
                    t = time.perf_counter()
                    n = gc.collect(2)
                    dt = (time.perf_counter() - t) * 1e3
                    _gc_stats["full_ms"] = dt
                    _gc_stats["full_n"] += 1
                    last_full = time.monotonic()
                    if os.environ.get("MOSHI_GC_FULL_LOG", "1") == "1" and (dt > 20 or _gc_stats["full_n"] % 10 == 1):
                        try:
                            rss = int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) // 1024
                        except Exception:  # noqa: BLE001
                            rss = -1
                        sys.stderr.write(f"[MoshiGC] pid {os.getpid()} full collection #{_gc_stats['full_n']}: "
                                         f"freed {n} objects in {dt:.0f} ms, rss {rss} MB\n")
                else:
                    gc.collect(1)
        threading.Thread(target=_young, daemon=True, name="moshi-gc-young").start()
    if os.environ.get("MOSHI_GC_FREEZE") == "1":
        import threading

        def _freeze():
            time.sleep(float(os.environ.get("MOSHI_GC_FREEZE_AFTER_S", "120")))
            gc.collect()
            gc.freeze()
            sys.stderr.write(f"[MoshiGC] pid {os.getpid()} froze {gc.get_freeze_count()} objects\n")
        threading.Thread(target=_freeze, daemon=True, name="moshi-gc-freeze").start()
    _lim = float(os.environ.get("MOSHI_GC_LOG", "1e9")) / 1e3
    _st = {}

    def _gc_cb(phase, info):
        if phase == "start":
            _st["t"] = time.perf_counter()
        else:
            dt = time.perf_counter() - _st.get("t", time.perf_counter())
            if dt > _lim:
                sys.stderr.write(f"[MoshiGC] pid {os.getpid()} gen{info.get('generation')} {dt * 1e3:.0f} ms "
                                 f"collected {info.get('collected')}\n")

    gc.callbacks.append(_gc_cb)

if os.environ.get("MOSHI_HEAP_LOG") and "serve_launcher" in open("/proc/self/cmdline", "rb").read().decode(errors="ignore"):
    # API-server process only: a gc.get_objects() scan in a worker during torch.compile tracing broke Dynamo
    # ("tupleobject.c: bad argument to internal function")
    # MOSHI_HEAP_LOG=<s>: every <s> seconds log the object count by type growth (top 8) for this process
    import gc as _gc
    import sys as _sys
    import threading as _th
    import time as _time
    from collections import Counter as _C

    def _heap():
        prev = None
        while True:
            _time.sleep(float(os.environ["MOSHI_HEAP_LOG"]))
            c = _C(type(o).__name__ for o in _gc.get_objects())
            if prev is not None:
                d = sorted(((c[k] - prev.get(k, 0), k) for k in c), reverse=True)[:8]
                _sys.stderr.write(f"[MoshiHeap] pid {os.getpid()} total {sum(c.values())} grow " +
                                  " ".join(f"{k}:+{v}" for v, k in d if v > 0) + "\n")
            prev = c
    _th.Thread(target=_heap, daemon=True, name="moshi-heap").start()

def _cmdline():
    try:
        return open("/proc/self/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
    except OSError:
        return ""


if os.environ.get("MOSHI_TRACEMALLOC") and "serve_launcher" in _cmdline():
    # MOSHI_TRACEMALLOC=<s>: API-server only; every <s> seconds log the top-10 allocation sites by size growth
    import sys as _s2
    import threading as _t2
    import time as _tm2
    import tracemalloc as _tr
    _tr.start(8)

    def _tm():
        prev = None
        while True:
            _tm2.sleep(float(os.environ["MOSHI_TRACEMALLOC"]))
            snap = _tr.take_snapshot().filter_traces([_tr.Filter(False, _tr.__file__)])
            if prev is not None:
                top = snap.compare_to(prev, "traceback")[:6]
                for st in top:
                    fr = " <- ".join(f"{f.filename.split('site-packages/')[-1]}:{f.lineno}" for f in st.traceback[:5])
                    _s2.stderr.write(f"[MoshiTM] +{st.size_diff / 1e6:.1f} MB ({st.count_diff:+d}) {fr}\n")
            prev = snap
    _t2.Thread(target=_tm, daemon=True, name="moshi-tm").start()

if os.environ.get("MOSHI_SWITCH_INTERVAL"):
    # MOSHI_SWITCH_INTERVAL=<seconds>: CPython GIL switch interval (default 0.005). In the API process the frontend
    # event loop and the orchestrator thread hand the GIL back and forth per frame; a waiting thread can sit up to
    # one interval before it gets the GIL. Applied to every process (cheap); matters where threads contend.
    import sys as _s3
    _s3.setswitchinterval(float(os.environ["MOSHI_SWITCH_INTERVAL"]))

if os.environ.get("MOSHI_API_CPUS") or os.environ.get("MOSHI_EC_CPUS"):
    # MOSHI_API_CPUS / MOSHI_EC_CPUS: pin the API-server process / stage engine-core processes to CPU lists so they
    # do not land on the TP workers' cores (and their hyperthread siblings)
    try:
        _cl = open("/proc/self/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")

        def _cpus(spec):
            out = set()
            for part in spec.split(","):
                a, _, b = part.partition("-")
                out |= set(range(int(a), int(b or a) + 1))
            return out
        if "serve_launcher" in _cl and os.environ.get("MOSHI_API_CPUS"):
            os.sched_setaffinity(0, _cpus(os.environ["MOSHI_API_CPUS"]))
    except Exception:  # noqa: BLE001
        pass

if os.environ.get("MOSHI_SHM_BUSY_S"):
    # MOSHI_SHM_BUSY_S=<seconds>: vLLM's shm MessageQueue readers (TP workers waiting for the scheduler broadcast, the
    # engine core waiting for worker results) busy-spin with sched_yield for busy_loop_s (default 1 s) after the last
    # read before blocking on the zmq notify socket. With a step every ~60 ms they never block -> each reader burns a
    # core. A few ms keeps the fast path for back-to-back messages and blocks between steps.
    try:
        import importlib.abc as _iab2
        import importlib.util as _iu2
        import sys as _s4
        _busy = float(os.environ["MOSHI_SHM_BUSY_S"])

        def _patch_sc(mod):
            SC = mod.SpinCondition
            if getattr(SC, "_moshi_busy", False):
                return
            _oi = SC.__init__

            def _init(self, *a, **k):
                _oi(self, *a, **k)
                if getattr(self, "is_reader", False):
                    self.busy_loop_s = _busy      # set after init (the reader branch assigns the default itself)
            SC.__init__ = _init
            SC._moshi_busy = True

        _NAME = "vllm.distributed.device_communicators.shm_broadcast"
        if _NAME in _s4.modules:
            _patch_sc(_s4.modules[_NAME])
        else:
            class _F2(_iab2.MetaPathFinder):
                def find_spec(self, fullname, path, target=None):
                    if fullname != _NAME:
                        return None
                    _s4.meta_path.remove(self)
                    spec = _iu2.find_spec(fullname)
                    if spec is None or spec.loader is None:
                        return spec
                    _oe = spec.loader.exec_module

                    def _ex(module):
                        _oe(module)
                        _patch_sc(module)
                    spec.loader.exec_module = _ex
                    return spec
            _s4.meta_path.insert(0, _F2())
    except Exception as _e:  # noqa: BLE001
        __import__("sys").stderr.write(f"[MoshiShm] patch failed: {_e}\n")


if os.environ.get("MOSHI_RESP_SLEEP_MS"):
    # MOSHI_RESP_SLEEP_MS=<ms>: the stage-0 engine core waits for the TP workers' step result by spinning on the shm
    # response queue for the whole device step (~50 ms, ~65% of a core). Sleep <ms> per empty poll instead of
    # sched_yield (results arrive at most <ms> later). Only the engine core's response queues (reader of
    # worker_response_mq) are affected: TP workers read the broadcast queue, which stays a fast spin.
    try:
        import importlib.abc as _iab3
        import importlib.util as _iu3
        import sys as _s5
        import time as _t5
        _rs = float(os.environ["MOSHI_RESP_SLEEP_MS"]) / 1e3
        _NAME3 = "vllm.v1.executor.multiproc_executor"

        def _patch_mp(mod):
            ME = mod.MultiprocExecutor
            if getattr(ME, "_moshi_rs", False):
                return
            ME._moshi_rs = True
            _orig_init_ex = ME._init_executor

            def _ie(self, *a, **k):
                r = _orig_init_ex(self, *a, **k)
                for mq in getattr(self, "response_mqs", []) or []:
                    sc = getattr(mq, "_spin_condition", None)
                    if sc is None or not getattr(sc, "is_reader", False):
                        continue
                    _ow = sc.wait

                    def _w(timeout_ms=None, _ow=_ow, _sc=sc):
                        if _t5.monotonic() <= _sc.last_read + _sc.busy_loop_s:
                            _t5.sleep(_rs)
                        else:
                            _ow(timeout_ms)
                    sc.wait = _w
                    _s5.stderr.write(f"[MoshiResp] response queue wait -> sleep {_rs * 1e3:.2f} ms (pid {os.getpid()})\n")
                return r
            ME._init_executor = _ie

        if _NAME3 in _s5.modules:
            _patch_mp(_s5.modules[_NAME3])
        else:
            class _F3(_iab3.MetaPathFinder):
                def find_spec(self, fullname, path, target=None):
                    if fullname != _NAME3:
                        return None
                    _s5.meta_path.remove(self)
                    spec = _iu3.find_spec(fullname)
                    if spec is None or spec.loader is None:
                        return spec
                    _oe = spec.loader.exec_module

                    def _ex(module):
                        _oe(module)
                        _patch_mp(module)
                    spec.loader.exec_module = _ex
                    return spec
            _s5.meta_path.insert(0, _F3())
    except Exception as _e:  # noqa: BLE001
        __import__("sys").stderr.write(f"[MoshiResp] patch failed: {_e}\n")

if os.environ.get("MOSHI_TM_ORCH"):
    # MOSHI_TM_ORCH="<t1>,<t2>,..." (seconds after start): in the duplex orchestrator child process only (a spawn child
    # of the API server, not a VLLM:: process), start tracemalloc and write a snapshot diff (top 40 by size, grouped by
    # traceback line) at each listed time to $MOSHI_TM_DIR/tm_<pid>_<t>.txt.
    _c = open("/proc/self/cmdline", "rb").read().decode(errors="ignore")
    if "spawn_main" in _c and "VLLM::" not in _c:
        import multiprocessing as _mp
        import threading as _th2
        import time as _t2
        import tracemalloc as _tm

        def _tm_run():
            # wait until this is the duplex orchestrator child (process name "duplex-engine") and sessions run:
            # start when $MOSHI_TM_DIR/tm_go exists (the run script touches it when the first session starts)
            _t2.sleep(5)
            if _mp.current_process().name != "duplex-engine":
                return
            go = os.path.join(os.environ.get("MOSHI_TM_DIR", "/tmp"), "tm_go")
            while not os.path.exists(go):
                _t2.sleep(2)
            _tm.start(int(os.environ.get("MOSHI_TM_FRAMES", "6")))
            t0 = _t2.time()
            base = None
            for t in [float(x) for x in os.environ["MOSHI_TM_ORCH"].split(",")]:
                _t2.sleep(max(0.0, t0 + t - _t2.time()))
                snap = _tm.take_snapshot().filter_traces((_tm.Filter(False, _tm.__file__),))
                out = os.path.join(os.environ.get("MOSHI_TM_DIR", "/tmp"), f"tm_{os.getpid()}_{int(t)}.txt")
                with open(out, "w") as f:
                    cur, peak = _tm.get_traced_memory()
                    f.write(f"traced {cur / 2**20:.1f} MB peak {peak / 2**20:.1f} MB\n")
                    snap = snap.filter_traces((_tm.Filter(False, "*linecache*"), _tm.Filter(False, "*tracemalloc*")))
                    stats = snap.compare_to(base, "traceback") if base is not None else snap.statistics("traceback")
                    for st in stats[:40]:
                        f.write(f"{st}\n")
                        for line in st.traceback.format()[-8:]:
                            f.write(f"    {line}\n")
                base = snap
        _th2.Thread(target=_tm_run, daemon=True, name="moshi-tm").start()

if os.environ.get("MOSHI_HEAP_ORCH"):
    # MOSHI_HEAP_ORCH=<s>: in the duplex orchestrator child ("duplex-engine"), every <s> seconds log the object-count
    # growth by type (top 15) and, from the 3rd report on, the referrer chain (types, 5 levels) of one instance of each
    # of the top 3 growing types. Diagnostic only: gc.get_objects() stalls the event loop ~1 s per report.
    _c3 = open("/proc/self/cmdline", "rb").read().decode(errors="ignore")
    if "spawn_main" in _c3 and "VLLM::" not in _c3:
        import gc as _gc3
        import multiprocessing as _mp3
        import sys as _sys3
        import threading as _th3
        import time as _t3
        from collections import Counter as _C3

        _skip = set()

        def _chain(o, depth=5):
            out, cur, seen = [], o, {id(o)} | _skip
            for _ in range(depth):
                refs = [r for r in _gc3.get_referrers(cur) if id(r) not in seen and not isinstance(r, type(_sys3._getframe()))
                        and r is not out]
                refs = [r for r in refs if not (isinstance(r, list) and len(r) > 20000)]
                if not refs:
                    break
                cur = refs[0]
                seen.add(id(cur))
                d = type(cur).__name__
                if isinstance(cur, dict):
                    ks = [k for k in list(cur.keys())[:4]]
                    d += f"(len {len(cur)}, keys {ks!r:.120})"
                elif isinstance(cur, (list, tuple, set)):
                    d += f"(len {len(cur)})"
                out.append(d)
            return " <- ".join(out)

        def _heap3():
            _t3.sleep(5)
            if _mp3.current_process().name != "duplex-engine":
                return
            prev, n = None, 0
            while True:
                _t3.sleep(float(os.environ["MOSHI_HEAP_ORCH"]))
                objs = _gc3.get_objects()
                _skip.clear()
                _skip.add(id(objs))
                c = _C3(type(o).__qualname__ for o in objs)
                n += 1
                if prev is not None:
                    grow = sorted(((c[k] - prev.get(k, 0), k) for k in c), reverse=True)[:15]
                    _sys3.stderr.write(f"[MoshiHeap] report {n}: {len(objs)} objects; growth: "
                                       + ", ".join(f"{k} +{d}" for d, k in grow) + "\n")
                    if n >= 3:
                        # live per-session objects: how many sessions' state is alive (vs the live session count)
                        for k in ("DuplexSessionRunner", "DuplexSessionContext", "DuplexSession", "_ResponseProjection",
                                  "RealtimeProjectionState", "ModelChannel", "DuplexPlaybackCursor",
                                  "OrchestratorRequestState", "DuplexOrchestratorRequestState", "RequestState",
                                  "OmniRequestState"):
                            if c.get(k):
                                _sys3.stderr.write(f"[MoshiHeap]   live {k}: {c[k]}\n")
                        tgt = os.environ.get("MOSHI_HEAP_CHAIN", "DuplexSessionRunner,_ResponseProjection,DuplexPlaybackCursor")
                        for k in tgt.split(","):
                            inst = [o for o in objs if type(o).__qualname__ == k]
                            _skip.add(id(inst))
                            if inst:
                                _sys3.stderr.write(f"[MoshiHeap]   chain {k} (oldest of {len(inst)}): {_chain(inst[0], 8)}\n")
                prev = c
                del objs
                if os.environ.get("MOSHI_HEAP_COLLECT", "0") == "1":
                    # does a full collection free the closed sessions? (count runners before / after)
                    nb = sum(1 for o in _gc3.get_objects() if type(o).__qualname__ == "DuplexSessionRunner")
                    freed = _gc3.collect()
                    na = sum(1 for o in _gc3.get_objects() if type(o).__qualname__ == "DuplexSessionRunner")
                    _sys3.stderr.write(f"[MoshiHeap]   gc.collect(): freed {freed}; DuplexSessionRunner {nb} -> {na}; "
                                       f"gc enabled {_gc3.isenabled()} counts {_gc3.get_count()} frozen {_gc3.get_freeze_count()}\n")
                    if na:
                        r = next(o for o in _gc3.get_objects() if type(o).__qualname__ == "DuplexSessionRunner")
                        _skip.add(id(r))
                        refs = _gc3.get_referrers(r)
                        _sys3.stderr.write("[MoshiHeap]   runner referrers: " + "; ".join(
                            f"{type(x).__qualname__}" + (f"(keys {list(x.keys())[:5]!r:.150})" if isinstance(x, dict) else
                                                         f"(len {len(x)})" if isinstance(x, (list, tuple, set)) else "")
                            for x in refs[:8]) + "\n")
                        for x in refs[:4]:
                            if isinstance(x, (list, dict, tuple, set)):
                                rr = _gc3.get_referrers(x)
                                _sys3.stderr.write(f"[MoshiHeap]     {type(x).__qualname__} held by: " + "; ".join(
                                    f"{type(y).__qualname__}" + (f"(keys {list(y.keys())[:6]!r:.200})" if isinstance(y, dict) else "")
                                    for y in rr[:6] if y is not refs) + "\n")
        _th3.Thread(target=_heap3, daemon=True, name="moshi-heap").start()
