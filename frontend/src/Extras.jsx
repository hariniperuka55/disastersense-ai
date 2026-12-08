import { useEffect, useState } from "react";

const API = "http://127.0.0.1:8000";

async function call(path, options) {
  const res = await fetch(API + path, options);
  if (!res.ok) {
    const e = await res.json().catch(() => ({}));
    throw new Error(typeof e.detail === "string" ? e.detail : res.statusText);
  }
  return res.json();
}

// Small badge in the top bar: online / offline, and which AI writer is available
export function StatusChip() {
  const [s, setS] = useState(null);
  useEffect(() => {
    const load = () => call("/status").then(setS).catch(() => setS(null));
    load();
    const t = setInterval(load, 15000);
    return () => clearInterval(t);
  }, []);
  if (!s) return null;
  return (
    <span className="chip" style={{ background: s.online ? "#2e9e5b" : "#6b7a89" }}
          title={`AI writer: ${s.llm}`}>
      {s.online ? "Online" : "Offline mode"} · AI: {s.llm}
    </span>
  );
}

// Button + text: a plain-language briefing of the latest run
export function BriefingCard({ runId }) {
  const [b, setB] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => { setB(null); setErr(""); }, [runId]);

  async function explain() {
    setBusy(true);
    setErr("");
    try { setB(await call(`/explain/${runId}`, { method: "POST" })); }
    catch (e) { setErr(e.message === "Failed to fetch" ? "Cannot reach the API." : e.message); }
    setBusy(false);
  }

  return (
    <div style={{ marginTop: 10 }}>
      <button className="secondary" onClick={explain} disabled={busy}>
        {busy ? "Writing..." : "Explain in plain words"}
      </button>
      {err && <div className="muted" style={{ marginTop: 6 }}>{err}</div>}
      {b && (
        <div style={{ marginTop: 8 }}>
          <div style={{ fontSize: 13 }}>{b.text}</div>
          <div className="muted" style={{ marginTop: 4 }}>
            Written by: {b.source}. The table above is the source of truth.
          </div>
        </div>
      )}
    </div>
  );
}