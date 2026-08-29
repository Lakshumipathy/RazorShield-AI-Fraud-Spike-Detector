import React from 'react';
import { ShieldCheck, AlertTriangle, AlertCircle, TrendingUp, Layers } from 'lucide-react';

export default function SummaryCards({ summary }) {
  if (!summary) return null;

  const {
    total_windows = 0,
    low_count = 0,
    medium_count = 0,
    high_count = 0,
    critical_count = 0,
    average_risk = 0,
    highest_risk_window = {}
  } = summary;

  const highCriticalTotal = high_count + critical_count;

  return (
    <div className="summary-grid">
      {/* Total Windows */}
      <div className="card">
        <div className="card-title">
          <span>Total Windows Processed</span>
          <Layers size={18} color="#94A3B8" />
        </div>
        <div className="card-value">{total_windows.toLocaleString()}</div>
        <div className="card-subtitle">10-minute transaction periods</div>
      </div>

      {/* Critical & High Alerts */}
      <div className="card">
        <div className="card-title">
          <span>Critical / High Spikes</span>
          <AlertTriangle size={18} color="#EF4444" />
        </div>
        <div className="card-value" style={{ color: highCriticalTotal > 0 ? '#EF4444' : '#10B981' }}>
          {highCriticalTotal}
        </div>
        <div className="card-subtitle">
          {critical_count} CRITICAL, {high_count} HIGH
        </div>
      </div>

      {/* Average Risk Score */}
      <div className="card">
        <div className="card-title">
          <span>Average Hybrid Risk</span>
          <TrendingUp size={18} color="#06B6D4" />
        </div>
        <div className="card-value" style={{ fontFamily: 'var(--font-mono)' }}>
          {average_risk.toFixed(4)}
        </div>
        <div className="card-subtitle">Score range [0.00, 1.00]</div>
      </div>

      {/* Highest Risk Window */}
      <div className="card">
        <div className="card-title">
          <span>Peak Alert Window</span>
          <AlertCircle size={18} color="#F97316" />
        </div>
        <div style={{ display: 'flex', alignItems: 'baseline', gap: '0.75rem' }}>
          <div className="card-value" style={{ fontFamily: 'var(--font-mono)' }}>
            WID {highest_risk_window.window_id ?? 'N/A'}
          </div>
          {highest_risk_window.risk_level && (
            <span className={`risk-badge ${highest_risk_window.risk_level.toLowerCase()}`}>
              {highest_risk_window.risk_level}
            </span>
          )}
        </div>
        <div className="card-subtitle">
          Score: {highest_risk_window.hybrid_risk_score?.toFixed(4) ?? '0.0000'} | t = {highest_risk_window.time_hours ?? 0}h
        </div>
      </div>
    </div>
  );
}
