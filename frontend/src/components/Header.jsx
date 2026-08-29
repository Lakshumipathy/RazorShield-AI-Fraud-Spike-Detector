import React, { useState } from 'react';
import { ShieldAlert, RefreshCw, CheckCircle2 } from 'lucide-react';

export default function Header({ isOnline, onRefresh, isRefreshing }) {
  const [toastMessage, setToastMessage] = useState(null);

  const handleRefreshClick = async () => {
    if (isRefreshing) return;
    await onRefresh();
    setToastMessage('Dashboard data refreshed successfully');
    setTimeout(() => {
      setToastMessage(null);
    }, 3000);
  };

  return (
    <header className="top-header">
      <div className="brand-title">
        <div style={{ background: 'rgba(59, 130, 246, 0.15)', padding: '0.625rem', borderRadius: '10px', display: 'flex' }}>
          <ShieldAlert size={28} color="#3B82F6" />
        </div>
        <div>
          <h1>RazorShield AI</h1>
          <div className="brand-subtitle">
            Fraud-Spike Detection & Investigation Assistant
            <span style={{ marginLeft: '0.75rem', padding: '0.15rem 0.5rem', background: 'rgba(59, 130, 246, 0.1)', color: '#60A5FA', borderRadius: '4px', fontSize: '0.7rem', fontWeight: '600', letterSpacing: '0.05em' }}>
              DEFENSE-ONLY
            </span>
          </div>
        </div>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
        {toastMessage && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.375rem', background: 'rgba(16, 185, 129, 0.15)', border: '1px solid rgba(16, 185, 129, 0.4)', color: '#10B981', padding: '0.375rem 0.75rem', borderRadius: '6px', fontSize: '0.75rem', fontWeight: '600' }}>
            <CheckCircle2 size={14} />
            {toastMessage}
          </div>
        )}

        <div className={`status-badge ${isOnline ? 'online' : 'offline'}`} role="status">
          <span className={`status-dot ${isOnline ? 'pulse' : ''}`} />
          {isOnline ? '● API ONLINE' : '● API OFFLINE'}
        </div>

        <button 
          onClick={handleRefreshClick}
          disabled={isRefreshing}
          aria-label="Refresh dashboard data"
          title="Refetch all dashboard telemetry data"
          className="refresh-data-btn"
        >
          <RefreshCw size={14} className={isRefreshing ? 'animate-spin' : ''} />
          {isRefreshing ? 'Refreshing...' : 'Refresh Data'}
        </button>
      </div>
    </header>
  );
}
