import React from 'react';
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend } from 'recharts';

export default function RiskDistribution({ summary }) {
  if (!summary) return null;

  const data = [
    { name: 'LOW', value: summary.low_count || 0, color: '#10B981' },
    { name: 'MEDIUM', value: summary.medium_count || 0, color: '#F59E0B' },
    { name: 'HIGH', value: summary.high_count || 0, color: '#F97316' },
    { name: 'CRITICAL', value: summary.critical_count || 0, color: '#EF4444' },
  ].filter(d => d.value > 0);

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const dataPoint = payload[0];
      return (
        <div style={{ background: '#1E293B', border: '1px solid #334155', padding: '0.5rem 0.75rem', borderRadius: '6px', fontSize: '0.8125rem', color: '#F8FAFC' }}>
          <span style={{ color: dataPoint.payload.color, fontWeight: '700' }}>{dataPoint.name}: </span>
          <span>{dataPoint.value} windows</span>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="card" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div className="card-title">
        <span>Risk Level Distribution</span>
      </div>
      <div style={{ flex: 1, minHeight: '220px', width: '100%' }}>
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              cx="50%"
              cy="50%"
              innerRadius={55}
              outerRadius={80}
              paddingAngle={4}
              dataKey="value"
            >
              {data.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={entry.color} stroke="#090D16" strokeWidth={2} />
              ))}
            </Pie>
            <Tooltip content={<CustomTooltip />} />
            <Legend
              verticalAlign="bottom"
              height={36}
              formatter={(value, entry) => (
                <span style={{ color: '#94A3B8', fontSize: '0.75rem', fontWeight: '600' }}>
                  {value} ({entry.payload.value})
                </span>
              )}
            />
          </PieChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
