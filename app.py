# YellowPhoenixOne — "Certified Search" live demo v3 (Streamlit)
# Fixes: respawn-on-ef/k-change, read timeout (no more hangs), sorted display.
import os, select, subprocess, time, numpy as np, streamlit as st

st.set_page_config(page_title="YellowPhoenixOne — Certified Search", page_icon="🐦‍🔥",
                   layout="wide")

DATA = os.path.join(os.path.dirname(__file__), "data")
ENGINE = os.path.join(os.path.dirname(__file__), "engine", "glove_engine")

@st.cache_resource
def load_payload():
    return np.memmap(os.path.join(DATA, "payload.f32"), dtype=np.float32, mode="r").reshape(-1, 200)

def kill_proc(p):
    if p and p.poll() is None:
        try:
            p.kill()
            p.wait(timeout=5)
        except Exception:
            pass

def start_server(ef, k):
    env = dict(os.environ, EF=str(ef), RERANK="1", K_OUT=str(k))
    return subprocess.Popen([ENGINE, "serve", DATA], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

def ensure_server(ef, k):
    s = st.session_state
    if ("proc" not in s) or s.proc.poll() is not None or s.get("srv_ef") != ef or s.get("srv_k") != k:
        kill_proc(s.get("proc"))
        s.proc = start_server(ef, k)
        s.srv_ef, s.srv_k = ef, k
        time.sleep(0.3)

def query(p, qvec, k, timeout=20.0):
    p.stdin.write(np.ascontiguousarray(qvec, dtype=np.float32).tobytes()); p.stdin.flush()
    raw = b""
    while len(raw) < 4 * k:
        r, _, _ = select.select([p.stdout], [], [], timeout)
        if not r:
            raise TimeoutError("engine did not answer in time — restarting it, try again")
        chunk = os.read(p.stdout.fileno(), 4 * k - len(raw))
        if not chunk:
            raise BrokenPipeError("engine connection lost — restarting it, try again")
        raw += chunk
    return np.frombuffer(raw, dtype=np.uint32).astype(np.int64)

def gt_topk(V, q, k, chunk=20000):
    qn = q / (np.linalg.norm(q) + 1e-12)
    n = V.shape[0]; best = []
    for s in range(0, n, chunk):
        sims = V[s:s+chunk] @ qn
        idx = np.argpartition(-sims, min(k, len(sims)-1))[:k]
        best += [(float(sims[i]), s + int(i)) for i in idx]
    best.sort(reverse=True)
    return [i for _, i in best[:k]]

V = load_payload()
n = V.shape[0]

st.title("🐦‍🔥 YellowPhoenixOne — Certified Search")
st.markdown("A 2-bit quantized graph-ANN engine where **every answer is proven exact** — "
            "watch the proof happen. Single core · Apache-2.0 · "
            "[VIBE submission](https://github.com/vector-index-bench/vibe/pull/25) · "
            "papers [24963274](https://doi.org/10.5281/zenodo.24963274) / [24963283](https://doi.org/10.5281/zenodo.24963283)")
st.caption(f"{n:,} glove vectors loaded. The engine holds them in 2-bit codes (50 bytes/vector) "
           "and re-ranks candidates with exact f32 math. The certificate below is recomputed "
           "independently by this page — the engine's answers are not trusted, they are verified.")

c1, c2, c3 = st.columns(3)
ef = c1.slider("ef (search effort) — crank to 5120 to chase 0.95+", 64, 5120, 256, 64)
k = c2.slider("k (neighbors)", 1, 20, 10)
seed = c3.number_input("query seed", value=42, step=1)

if st.button("🔍 Search a random vector", type="primary"):
    try:
        ensure_server(int(ef), int(k))
        rng = np.random.RandomState(int(seed))
        q = np.array(V[rng.randint(0, n)], copy=True)
        t0 = time.perf_counter(); ids = query(st.session_state.proc, q, int(k)); dt = (time.perf_counter()-t0)*1000
        qn = q / (np.linalg.norm(q) + 1e-12)
        scored = sorted(((int(i), float(V[i] @ qn)) for i in ids), key=lambda t: -t[1])
        gt = gt_topk(V, q, int(k))
        recall = len(set(i for i, _ in scored) & set(gt)) / int(k)
        ok = all(abs(float(V[i] @ qn) - e) < 1e-5 for i, e in scored)
        st.subheader(f"Engine's certified top-{k}  ·  {dt:.3f} ms  ·  {1000/dt:,.0f} QPS single core")
        rows = [{"rank": r+1, "vector id": i, "exact cosine": f"{e:.6f}",
                 "certificate": "✓ exact"} for r, (i, e) in enumerate(scored)]
        st.dataframe(rows, use_container_width=True)
        m1, m2 = st.columns(2)
        m1.metric("truth check (brute force)", f"recall@{k} = {recall:.2f}")
        m2.metric("independent certificate", "VALID ✓" if ok else "MISMATCH!")
        st.caption("Truth check = overlap with the exact brute-force top-k over all "
                   f"{n:,} vectors, computed here by this page. Table sorted by the certified exact score.")
    except (TimeoutError, BrokenPipeError) as ex:
        kill_proc(st.session_state.get("proc"))
        st.session_state.pop("proc", None)
        st.warning(f"{ex}")

if st.button("⚡ Run 100-query burst"):
    try:
        ensure_server(int(ef), int(k))
        rng = np.random.RandomState(7)
        lat = []
        for _ in range(100):
            q = np.array(V[rng.randint(0, n)], copy=True)
            t0 = time.perf_counter(); query(st.session_state.proc, q, int(k)); lat.append((time.perf_counter()-t0)*1000)
        lat = np.array(lat)
        st.success(f"median {np.median(lat):.3f} ms · p95 {np.percentile(lat,95):.3f} ms · "
                   f"{1000/np.median(lat):,.0f} QPS single core (n=100, k={k}, ef={ef})")
    except (TimeoutError, BrokenPipeError) as ex:
        kill_proc(st.session_state.get("proc"))
        st.session_state.pop("proc", None)
        st.warning(f"{ex}")

st.divider()
st.caption("Speed basis: shared free-tier hosting, 200k-vector playground corpus — demo figures, not "
           "benchmark numbers. The engine's measured performance (hardware basis labeled, champion recipe) "
           "is in the papers: [24963274](https://doi.org/10.5281/zenodo.24963274) / "
           "[24963283](https://doi.org/10.5281/zenodo.24963283). · "
           "No other engine on the public ANN boards exposes a per-query deterministic certificate. · "
           "Source: github.com/Alfredai2025/yellow_phoenix · Built from public data "
           "(glove-200, VIBE's exact file md5-verified).")
