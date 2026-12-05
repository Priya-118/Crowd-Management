
import React, { useEffect, useState } from "react";

export default function ForecastPanel({ selectedRun }) {
  const [data, setData] = useState(null);
  const [index, setIndex] = useState(0);

  useEffect(() => {
    fetch("/crowd_forecast.json")
      .then(r => {
        if (!r.ok) throw new Error("Forecast unavailable");
        return r.json();
      })
      .then(setData)
      .catch(console.error);
  }, []);

  if (!data || selectedRun?.id !== data.run_id) return null;

  const rows = data.records;
  const point = rows[index];

  const max = Math.max(
    1, ...rows.map(r => Math.max(r.actual, r.predicted))
  );

  const line = key => rows.map((r, i) =>
    `${30 + i / Math.max(1, rows.length - 1) * 740},${190 - r[key] / max * 160}`
  ).join(" ");

  return (
    <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-5 shadow-sm">

      <div className="flex justify-between items-center flex-wrap gap-2">
        <div>
          <h2 className="font-bold text-lg text-slate-800">
            AI Crowd Forecasting & Risk Assessment
          </h2>
          <p className="text-xs text-slate-500">
            LSTM ensemble | 30-frame prediction horizon
          </p>
        </div>

        <span className="bg-blue-50 text-blue-700 rounded-lg px-3 py-2 text-xs font-semibold">
          Offline validated demo
        </span>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {[
          ["Forecast target", point.frame],
          ["Predicted crowd", point.predicted],
          ["Actual crowd", point.actual],
          ["Elevated occupancy alerts",
            point.zones.filter(z => z.alert).length]
        ].map(([label, value]) => (
          <div key={label} className="border rounded-xl p-4 bg-slate-50">
            <p className="text-xs text-slate-500">{label}</p>
            <p className="text-2xl font-bold text-slate-800 mt-2">
              {value}
            </p>
          </div>
        ))}
      </div>

      <div className="border rounded-xl p-4">
        <h3 className="text-sm font-bold mb-3">
          Actual vs Predicted Crowd Occupancy
        </h3>

        <svg viewBox="0 0 800 220" className="w-full">
          {[0, 1, 2, 3, 4].map(i => (
            <g key={i}>
              <line x1="30" x2="770"
                y1={190-i*40} y2={190-i*40}
                stroke="#e2e8f0"/>
              <text x="4" y={194-i*40}
                fontSize="10" fill="#64748b">
                {Math.round(max*i/4)}
              </text>
            </g>
          ))}

          <polyline points={line("actual")}
            fill="none" stroke="#0d9488" strokeWidth="2"/>

          <polyline points={line("predicted")}
            fill="none" stroke="#2563eb" strokeWidth="2"/>

          <line
            x1={30+index/Math.max(1,rows.length-1)*740}
            x2={30+index/Math.max(1,rows.length-1)*740}
            y1="20" y2="190"
            stroke="#64748b" strokeDasharray="4 4"/>

          <text x="30" y="210" fontSize="11">
            Frame {rows[0].frame}
          </text>

          <text x="690" y="210" fontSize="11">
            Frame {rows[rows.length-1].frame}
          </text>
        </svg>

        <div className="flex gap-5 text-xs justify-center">
          <span className="text-teal-600">Actual occupancy</span>
          <span className="text-blue-600">Predicted occupancy</span>
        </div>
      </div>

      <div>
        <label className="text-sm font-semibold">
          Explore forecast frame: {point.frame}
        </label>

        <input type="range" min="0"
          max={rows.length-1}
          value={index}
          onChange={e => setIndex(Number(e.target.value))}
          className="w-full mt-3 accent-teal-600"/>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {point.zones.map(z => (
          <div key={z.zone}
            className={`rounded-xl border p-4 ${
              z.alert
                ? "bg-amber-50 border-amber-300"
                : "bg-emerald-50 border-emerald-200"
            }`}>

            <h3 className="font-bold">{z.zone.replace("_", " ")}</h3>

            <p className="text-xs mt-2">Current: {z.current}</p>
            <p className="text-xs">Forecast: {z.predicted}</p>
            <p className="text-xs">Risk score: {z.score}</p>

            <p className="font-bold text-xs mt-3">
              {z.alert ? "Elevated occupancy" : "Below alert threshold"}
            </p>
          </div>
        ))}
      </div>

      <p className="text-xs text-slate-500">
        Precomputed held-out test forecasts for the selected demo video.
        Risk indicators use calibrated relative occupancy thresholds,
        not certified physical safety limits.
      </p>

    </section>
  );
}
