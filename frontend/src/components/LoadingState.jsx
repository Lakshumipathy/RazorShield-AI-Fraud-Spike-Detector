import React from 'react';
import { ShieldAlert } from 'lucide-react';

function SkeletonBlock({ width = '100%', height = '1rem', style = {} }) {
  return (
    <div
      className="skeleton"
      style={{ width, height, borderRadius: '6px', ...style }}
    />
  );
}

export default function LoadingState({ message = 'Loading RazorShield AI...' }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Animated header message */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', padding: '1rem 1.25rem', background: 'var(--bg-card)', border: '1px solid var(--border-color)', borderRadius: '12px' }}>
        <ShieldAlert size={20} color="#3B82F6" className="animate-spin" style={{ animation: 'spin 2s linear infinite', flexShrink: 0 }} />
        <div>
          <div style={{ fontWeight: '600', color: 'var(--text-primary)', fontSize: '0.9375rem' }}>{message}</div>
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.125rem' }}>Analyzing fraud-spike risk windows...</div>
        </div>
      </div>

      {/* Skeleton KPI cards */}
      <div className="summary-grid">
        {[0, 1, 2, 3].map(i => (
          <div key={i} className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
              <SkeletonBlock width="55%" height="0.75rem" />
              <SkeletonBlock width="18px" height="18px" style={{ borderRadius: '4px' }} />
            </div>
            <SkeletonBlock width="40%" height="1.75rem" style={{ marginBottom: '0.5rem' }} />
            <SkeletonBlock width="65%" height="0.65rem" />
          </div>
        ))}
      </div>

      {/* Skeleton charts */}
      <div className="charts-grid">
        <div className="card" style={{ minHeight: '280px' }}>
          <SkeletonBlock width="50%" height="0.75rem" style={{ marginBottom: '1.5rem' }} />
          <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '200px' }}>
            <div className="skeleton" style={{ width: '160px', height: '160px', borderRadius: '50%' }} />
          </div>
        </div>
        <div className="card" style={{ minHeight: '280px' }}>
          <SkeletonBlock width="40%" height="0.75rem" style={{ marginBottom: '1.5rem' }} />
          <SkeletonBlock width="100%" height="200px" />
        </div>
      </div>

      {/* Skeleton table */}
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.75rem' }}>
          <SkeletonBlock width="160px" height="0.875rem" />
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            {[0, 1, 2, 3, 4].map(i => <SkeletonBlock key={i} width="60px" height="30px" style={{ borderRadius: '6px' }} />)}
          </div>
          <SkeletonBlock width="200px" height="30px" style={{ borderRadius: '6px' }} />
        </div>
        <div className="table-container">
          <table className="data-table">
            <thead>
              <tr>
                {['Window ID', 'Time (Hours)', 'Risk Level', 'Hybrid Risk Score', 'Action Required', ''].map(h => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[0, 1, 2, 3, 4].map(i => (
                <tr key={i}>
                  {[0, 1, 2, 3, 4, 5].map(j => (
                    <td key={j}><SkeletonBlock width={j === 5 ? '16px' : '80%'} height="0.75rem" /></td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <style>{`
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>
    </div>
  );
}
