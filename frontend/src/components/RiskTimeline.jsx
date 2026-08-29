import React from 'react';
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine } from 'recharts';

export default function RiskTimeline({ windows, onSelectWindow, selectedWindowId }) {
  if (!windows || windows.length === 0) return null;

  // Chronological order for time series chart
  const timelineData = [...windows].sort((a, b) => a.window_id - b.window_id);

  const CustomDot = (props) => {
    const { cx, cy, payload } = props;
    if (!cx || !cy) return null;

    const isHighOrCritical = payload.risk_level === 'HIGH' || payload.risk_level === 'CRITICAL';
    const isSelected = payload.window_id === selectedWindowId;

    if (isHighOrCritical || isSelected) {
      const color = payload.risk_level === 'CRITICAL' ? '#EF4444' : payload.risk_level === 'HIGH' ? '#F97316' : '#3B82F6';
      return (
        <circle
          cx={cx}
          cy={cy}
          r={isSelected ? 6 : 4}
          fill={color}
          stroke="#090D16"
          strokeWidth={2}
          cursor="pointer"
          onClick={() => onSelectWindow(payload.window_id)}
        />
      );
    }
    return null;
  };

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const d = payload[0].payload;
      return (
        <div style={{ background: '#1E293B', border: '1px solid #334155', padding: '0.625rem 0.875rem', borderRadius: '8px', fontSize: '0.8125rem', color: '#F8FAFC' }}>
          <div style={{ fontWeight: '700', marginBottom: '0.25rem', display: 'flex', justifyContent: 'space-between', gap: '1rem' }}>
            <span>Window #{d.window_id}</span>
            <span className={`risk-badge ${d.risk_level.toLowerCase()}`} style={{ fontSize: '0.65rem' }}>{d.risk_level}</span>
          </div>
          <div>Time: <span style={{ color: '#94A3B8' }}>{d.time_hours}h</span></div>
          <div>Hybrid Risk: <span style={{ fontFamily: 'var(--font-mono)', fontWeight: '700', color: '#06B6D4' }}>{d.hybrid_risk_score.toFixed(4)}</span></div>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="card" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div className="card-title">
        <span>Risk Timeline (Chronological Hybrid Score)</span>
        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Click point to investigate</span>
      </div>
      <div style={{ flex: 1, minHeight: '220px', width: '100%' }}>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={timelineData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <defs>
              <linearGradient id="riskGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#3B82F6" stopOpacity={0.4} />
                <stop offset="95%" stopColor="#3B82F6" stopOpacity={0.0} />
              </linearGradient>
            </defs>
            <XAxis dataKey="window_id" tick={{ fill: '#64748B', fontSize: 11 }} tickLine={false} />
            <YAxis domain={[0, 1]} tick={{ fill: '#64748B', fontSize: 11 }} tickLine={false} />
            <Tooltip content={<CustomTooltip />} />
            <ReferenceLine y={0.75} stroke="#EF4444" strokeDasharray="3 3" label={{ value: 'CRITICAL (0.75)', fill: '#EF4444', fontSize: 10 }} />
            <ReferenceLine y={0.50} stroke="#F97316" strokeDasharray="3 3" label={{ value: 'HIGH (0.50)', fill: '#F97316', fontSize: 10 }} />
            <Area
              type="monotone"
              dataKey="hybrid_risk_score"
              stroke="#3B82F6"
              strokeWidth={2}
              fillOpacity={1}
              fill="url(#riskGradient)"
              dot={<CustomDot />}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
