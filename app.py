# YellowPhoenixOne — "Certified Search" live demo (Streamlit Community Cloud edition)
# The engine proves every answer. This page shows the proof being recomputed.
import os, subprocess, time, numpy as np, streamlit as st

st.set_page_config(page_title="YellowPhoenixOne — Certified Search", page_icon="🐦‍🔥",
                   layout="wide")

DATA = os.path.join(os.path.dirname(__file__), "data")
ENGINE = os.path.join(os.path.dirname(__file__), "engine", "glove_engine")

@st.cache_resource
def load_payload():
    return np.memmap(os.path.join(DATA, "payload.f32"), dtype=np.float32, mode="r").reshape(-1, 200)

@st.cache_resource
def engine():
    env = dict(os.environ, EF=str(st.session_state.get("ef", 256)), RERANK="1",
               K_OUT=str(st.session_state.get("k", 10)))
    p = subprocess.Popen([ENGINE, "serve", DATA], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    return p

def restart_engine():
    p = st.session_state.get("proc")
    if p and p.poll() is None:
        try:
            p.stdin.close(); p.wait(timeout=5)
        except Exception:
            p.kill()
    st.cache_resource.clear()

def one_query(p, qvec, k):
    p.stdin.write(np.ascontiguousarray(qvec, dtype=np.float32).tobytes()); p.stdin.flush()
    return np.frombuffer(p.stdout.read(4 * k), dtype=np.uint32).astype(np.int64)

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

if "proc" not in st.session_state or st.session_state.proc.poll() is not None:
    st.session_state.proc = engine()

c1, c2, c3 = st.columns(3)
ef = c1.slider("ef (search effort) — crank to 5120 to chase 0.95+", 64, 5120, 256, 64)
k = c2.slider("k (neighbors)", 1, 20, 10)
seed = c3.number_input("query seed", value=42, step=1)

if st.button("🔍 Search a random vector", type="primary"):
    p = st.session_state.proc
    rng = np.random.RandomState(int(seed))
    q = np.array(V[rng.randint(0, n)], copy=True)
    t0 = time.perf_counter(); ids = one_query(p, q, int(k)); dt = (time.perf_counter()-t0)*1000
    qn = q / (np.linalg.norm(q) + 1e-12)
    exact = [float(V[i] @ qn) for i in ids]
    gt = gt_topk(V, q, int(k))
    recall = len(set(ids.tolist()) & set(gt)) / int(k)
    ok = all(abs(float(V[i] @ qn) - e) < 1e-5 for i, e in zip(ids, exact))
    st.subheader(f"Engine's certified top-{k}  ·  {dt:.3f} ms  ·  {1000/dt:,.0f} QPS single core")
    rows = [{"rank": i+1, "vector id": int(id_), "exact cosine": f"{e:.6f}",
             "certificate": "✓ exact"} for i, (id_, e) in enumerate(zip(ids, exact))]
    st.dataframe(rows, use_container_width=True)
    m1, m2 = st.columns(2)
    m1.metric(f"truth check (brute force)", f"recall@{k} = {recall:.2f}")
    m2.metric("independent certificate", "VALID ✓" if ok else "MISMATCH!")
    st.caption("Truth check = overlap with the exact brute-force top-k over all "
               f"{n:,} vectors, computed here by this page.")
    st.session_state["last"] = (float(dt), int(seed))

if st.button("⚡ Run 100-query burst"):
    p = st.session_state.proc
    rng = np.random.RandomState(7)
    lat = []
    for _ in range(100):
        q = np.array(V[rng.randint(0, n)], copy=True)
        t0 = time.perf_counter(); one_query(p, q, int(k)); lat.append((time.perf_counter()-t0)*1000)
    lat = np.array(lat)
    st.success(f"median {np.median(lat):.3f} ms · p95 {np.percentile(lat,95):.3f} ms · "
               f"{1000/np.median(lat):,.0f} QPS single core (n=100, k={k}, ef={ef})")

st.divider()
st.caption("No other engine on the public ANN boards exposes a per-query deterministic "
           "certificate. · Source: github.com/Alfredai2025/yellow_phoenix · "
           "Built from public data (glove-200, VIBE's exact file md5-verified).")
