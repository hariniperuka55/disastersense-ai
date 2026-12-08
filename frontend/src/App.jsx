import { useEffect, useState } from "react";
import { CircleMarker, MapContainer, Marker, Polyline, Popup, TileLayer } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import "./App.css";
import { BriefingCard, StatusChip } from "./Extras";

const API = "http://127.0.0.1:8000";
const COLORS = { Monitor: "#2e9e5b", Alert: "#e0b100", "Pre-position": "#ee8a1c", Evacuate: "#d6322d" };
const emoji = (e) => L.divIcon({ html: e, className: "emoji-icon", iconSize: [24, 24] });
const shelterIcon = emoji("🏠");
const boatIcon = emoji("🚤");

async function api(path, options) {
  const res = await fetch(API + path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    const d = err.detail;
    throw new Error(typeof d === "string" ? d : d ? JSON.stringify(d) : res.statusText);
  }
  return res.json();
}

const cls = (text) => text.replace(" ", "-");

export default function App() {
  const [range, setRange] = useState(null);
  const [hour, setHour] = useState(null);
  const [slider, setSlider] = useState(null);
  const [zones, setZones] = useState([]);
  const [resources, setResources] = useState({ shelters: [], boats: [] });
  const [result, setResult] = useState(null);
  const [approval, setApproval] = useState(null);
  const [reports, setReports] = useState([]);
  const [decisions, setDecisions] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [form, setForm] = useState({ zone_id: "", text: "", trust: 0.8 });

  const fail = (e) => setError(e.message === "Failed to fetch"
    ? "Cannot reach the API. Is the server running (uvicorn api.main:app --reload)?" : e.message);

  const loadReports = () => api("/reports").then(setReports).catch(fail);
  const loadDecisions = () => api("/decisions").then(setDecisions).catch(fail);

  // first load
  useEffect(() => {
    api("/hours").then(setRange).catch(fail);
    api("/resources").then(setResources).catch(fail);
    loadReports();
    loadDecisions();
  }, []);

  // load zones whenever the hour changes
  useEffect(() => {
    let alive = true;
    api(`/zones${hour == null ? "" : `?hour=${hour}`}`)
      .then((d) => {
        if (!alive) return;
        setZones(d.zones);
        if (hour == null) { setHour(d.hour); setSlider(d.hour); }
        setError("");
      })
      .catch(fail);
    setResult(null);
    setApproval(null);
    return () => { alive = false; };
  }, [hour]);

  // wait a moment after the slider stops moving
  useEffect(() => {
    if (slider == null || slider === hour) return;
    const t = setTimeout(() => setHour(slider), 400);
    return () => clearTimeout(t);
  }, [slider, hour]);

  async function runSystem() {
    setBusy(true);
    setError("");
    try {
      const r = await api("/run", { method: "POST", body: JSON.stringify({ hour }) });
      setResult(r);
      setApproval(null);
      loadDecisions();
    } catch (e) { fail(e); }
    setBusy(false);
  }

  async function approve() {
    try {
      setApproval(await api(`/approve/${result.run_id}`, { method: "POST" }));
      loadDecisions();
    } catch (e) { fail(e); }
  }

  async function sendReport() {
    if (!form.zone_id || form.text.trim().length < 3) { setError("Choose a zone and type a report."); return; }
    try {
      await api("/reports", {
        method: "POST",
        body: JSON.stringify({ zone_id: Number(form.zone_id), text: form.text, source_trust: Number(form.trust) }),
      });
      setForm({ ...form, text: "" });
      setError("");
      loadReports();
    } catch (e) { fail(e); }
  }

  async function clearReports() {
    await api("/reports", { method: "DELETE" }).catch(fail);
    loadReports();
  }

  // combine the plain zones with the result of a run (if there is one)
  const byId = Object.fromEntries((result?.zones ?? []).map((z) => [z.zone_id, z]));
  const view = zones.map((z) => ({ ...z, ...(byId[z.zone_id] ?? {}) }));
  const coord = Object.fromEntries(zones.map((z) => [z.name, [z.lat, z.lon]]));
  const counts = view.reduce((a, z) => ({ ...a, [z.action]: (a[z.action] ?? 0) + 1 }), {});
  const zoneName = Object.fromEntries(zones.map((z) => [z.zone_id, z.name]));
  const toDo = (result?.issues ?? []).filter((i) => !i.fixable);
  const waiting = (result?.alerts ?? []).filter((a) => a.status.startsWith("QUEUED")).length;

  return (
    <div className="app">
      <div className="topbar">
        <h1>DisasterSense AI</h1>
                <StatusChip />
        {range && slider != null && (
          <div className="hour">
            Time (hour {slider}):
            <input type="range" min={range.min} max={range.max} value={slider}
                   onChange={(e) => setSlider(Number(e.target.value))} />
          </div>
        )}
        <button onClick={runSystem} disabled={busy || hour == null}>
          {busy ? "Working..." : "Run system"}
        </button>
        <div className="row">
          {Object.keys(COLORS).map((a) => (
            <span key={a} className={`chip ${cls(a)}`}>{a}: {counts[a] ?? 0}</span>
          ))}
        </div>
      </div>
      {error && <div className="error">{error}</div>}

      <div className="layout">
        <div className="mapbox">
          <MapContainer center={[17.41, 78.48]} zoom={11} scrollWheelZoom>
            <TileLayer attribution="&copy; OpenStreetMap contributors"
                       url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" />
            {(result?.shelters.plan ?? []).map((p, i) =>
              coord[p.from_zone] && coord[p.shelter_zone] && (
                <Polyline key={i} positions={[coord[p.from_zone], coord[p.shelter_zone]]}
                          pathOptions={{ color: "#0b5cad", weight: 2 + p.people / 150, dashArray: "6 6" }}>
                  <Popup>{p.people} people: {p.from_zone} to shelter {p.shelter_id} ({p.shelter_zone})</Popup>
                </Polyline>
              ))}
            {view.map((z) => (
              <CircleMarker key={z.zone_id} center={[z.lat, z.lon]}
                            radius={8 + Math.sqrt(z.population) / 20}
                            pathOptions={{ color: COLORS[z.action], fillColor: COLORS[z.action], fillOpacity: 0.55 }}>
                <Popup>
                  <b>{z.name}</b><br />
                  Action: {z.action}<br />
                  Flood chance: {Math.round(z.flood_prob * 100)}%<br />
                  Urgency: {z.urgency}<br />
                  {z.reason ?? "Press 'Run system' to see the reason."}
                </Popup>
              </CircleMarker>
            ))}
            {resources.shelters.map((s, i) => (
              <Marker key={`s${s.shelter_id}`} icon={shelterIcon}
                      position={[s.lat + 0.008, s.lon + (i % 4) * 0.003 - 0.004]}>
                <Popup>Shelter {s.shelter_id} in {s.zone}<br />Capacity: {s.capacity}</Popup>
              </Marker>
            ))}
            {resources.boats.map((b, i) => (
              <Marker key={`b${b.boat_id}`} icon={boatIcon}
                      position={[b.lat - 0.008, b.lon + (i % 4) * 0.003 - 0.004]}>
                <Popup>Boat {b.boat_id} based in {b.zone}<br />Seats: {b.seats}</Popup>
              </Marker>
            ))}
          </MapContainer>
        </div>

        <div className="side">
          {result && (
            <div className="card">
              <h2>For the human coordinator</h2>
              {toDo.length === 0 ? <div className="muted">Nothing extra to handle.</div> : (
                <ul>{toDo.map((i, k) => <li key={k}><b>{i.zone}:</b> {i.detail}</li>)}</ul>
              )}
              <div className="row" style={{ marginTop: 10 }}>
                <button onClick={approve} disabled={!!approval || waiting === 0}>
                  Approve {waiting} evacuation alert{waiting === 1 ? "" : "s"}
                </button>
              </div>
              {approval && (
                <ul style={{ marginTop: 8 }}>
                  {approval.sent.map((s, i) => <li key={i}>{s.zone}: {s.status}</li>)}
                </ul>
              )}
                            <BriefingCard runId={result.run_id} />
              <details style={{ marginTop: 8 }}>
                <summary>What the system did</summary>
                <ul>{result.log.map((l, i) => <li key={i}>{l}</li>)}</ul>
              </details>
            </div>
          )}

          <div className="card">
            <h2>Zones (most urgent first)</h2>
            <table>
              <tbody>
                {[...view].sort((a, b) => b.urgency - a.urgency).map((z) => (
                  <tr key={z.zone_id}>
                    <td><b>{z.name}</b><div className="muted">{z.reason}</div></td>
                    <td>{Math.round(z.flood_prob * 100)}%</td>
                    <td><span className={`chip ${cls(z.action)}`}>{z.action}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="card">
            <h2>Citizen reports</h2>
            <div className="field">Zone
              <select value={form.zone_id} onChange={(e) => setForm({ ...form, zone_id: e.target.value })}>
                <option value="">Choose a zone</option>
                {zones.map((z) => <option key={z.zone_id} value={z.zone_id}>{z.name}</option>)}
              </select>
            </div>
            <div className="field">Report
              <input type="text" value={form.text} placeholder="Water is entering houses near..."
                     onChange={(e) => setForm({ ...form, text: e.target.value })} />
            </div>
            <div className="field">How reliable is the sender? ({form.trust})
              <input type="range" min="0" max="1" step="0.05" value={form.trust}
                     onChange={(e) => setForm({ ...form, trust: e.target.value })} />
            </div>
            <div className="row">
              <button onClick={sendReport}>Send report</button>
              <button className="secondary" onClick={clearReports}>Clear all</button>
            </div>
            {reports.length > 0 && (
              <table style={{ marginTop: 8 }}>
                <tbody>
                  {reports.slice(-5).reverse().map((r, i) => (
                    <tr key={i}>
                      <td>{zoneName[r.zone_id]}<div className="muted">{r.text}</div></td>
                      <td><span className={`chip ${cls(r.verdict)}`}>{r.verdict}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            <div className="muted" style={{ marginTop: 6 }}>
              Reports count the next time you press "Run system".
            </div>
          </div>

          <div className="card">
            <h2>Decision log</h2>
            {decisions.length === 0 ? <div className="muted">No runs yet.</div> : (
              <table>
                <tbody>
                  {decisions.map((d) => (
                    <tr key={d.run_id}>
                      <td>#{d.run_id}<div className="muted">{d.created.replace("T", " ")}</div></td>
                      <td>hour {d.hour}</td>
                      <td>{Object.entries(d.counts).map(([k, v]) => `${v} ${k}`).join(", ")}
                        {d.approved && <div className="muted">approved</div>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}