import React from 'react';
import { AlertOctagon, RefreshCw } from 'lucide-react';

export default function ErrorState({ error, onRetry }) {
  return (
    <div className="state-container">
      <div style={{ background: 'rgba(239, 68, 68, 0.1)', padding: '1rem', borderRadius: '50%', marginBottom: '1rem' }}>
        <AlertOctagon size={48} color="#EF4444" aria-hidden="true" />
      </div>
      <h2 style={{ fontSize: '1.25rem', fontWeight: '700', color: '#F8FAFC', marginBottom: '0.5rem' }}>
        ⚠ Backend API Offline
      </h2>
      <p style={{ color: 'var(--text-secondary)', maxWidth: '480px', fontSize: '0.875rem', lineHeight: '1.6', marginBottom: '0.5rem' }}>
        Unable to connect to the RazorShield AI API. Please ensure the backend is running:
      </p>
      <code style={{ display: 'block', background: '#1E293B', padding: '0.5rem 1rem', borderRadius: '6px', fontFamily: 'var(--font-mono)', fontSize: '0.8125rem', color: '#94A3B8', marginBottom: '0.75rem' }}>
        uvicorn backend.api:app --reload --port 8000
      </code>
      {error && (
        <div style={{ margin: '0.5rem 0 0.75rem', padding: '0.75rem 1rem', background: '#1E293B', borderLeft: '3px solid #EF4444', borderRadius: '0 6px 6px 0', fontSize: '0.8125rem', color: '#FCA5A5', fontFamily: 'var(--font-mono)', textAlign: 'left', maxWidth: '480px', width: '100%' }}>
          {error}
        </div>
      )}
      <button
        className="retry-btn"
        onClick={onRetry}
        aria-label="Retry connecting to the backend API"
        style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem' }}
      >
        <RefreshCw size={16} aria-hidden="true" /> Retry Connection
      </button>
    </div>
  );
}
