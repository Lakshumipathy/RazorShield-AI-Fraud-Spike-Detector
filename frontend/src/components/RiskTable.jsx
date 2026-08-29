import React, { useState } from 'react';
import { Filter, Search, ChevronRight, X } from 'lucide-react';

const FILTER_LEVELS = ['ALL', 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'];

const ACTION_LABELS = {
  CRITICAL: 'Immediate Investigation',
  HIGH: 'Prioritize Fraud Review',
  MEDIUM: 'Monitor Activity',
  LOW: 'Normal Processing',
};

export default function RiskTable({ windows, selectedWindowId, onSelectWindow, activeFilter, onFilterChange }) {
  const [searchTerm, setSearchTerm] = useState('');

  if (!windows) return null;

  // Normalize: strip leading '#' and whitespace
  const normalizedSearch = searchTerm.trim().replace(/^#/, '');

  const filteredWindows = windows.filter(w => {
    const matchesFilter = activeFilter === 'ALL' || w.risk_level === activeFilter;
    const matchesSearch =
      normalizedSearch === '' ||
      w.window_id.toString().includes(normalizedSearch) ||
      w.risk_level.toLowerCase().includes(normalizedSearch.toLowerCase());
    return matchesFilter && matchesSearch;
  });

  const hasSearch = normalizedSearch !== '';
  const isEmpty = filteredWindows.length === 0;

  return (
    <div className="card">
      <div className="filter-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <Filter size={18} color="#94A3B8" aria-hidden="true" />
          <span style={{ fontWeight: '600', fontSize: '0.875rem', color: 'var(--text-primary)' }}>
            Risk Windows ({filteredWindows.length})
          </span>
        </div>

        <div className="filter-buttons" role="group" aria-label="Filter by risk level">
          {FILTER_LEVELS.map(level => (
            <button
              key={level}
              className={`filter-btn ${activeFilter === level ? 'active' : ''}`}
              onClick={() => onFilterChange(level)}
              aria-pressed={activeFilter === level}
              aria-label={`Filter by ${level}`}
            >
              {level}
            </button>
          ))}
        </div>

        <div style={{ position: 'relative', width: '200px' }}>
          <label htmlFor="window-search" className="sr-only">Search by Window ID</label>
          <Search size={14} color="#64748B" style={{ position: 'absolute', left: '10px', top: '50%', transform: 'translateY(-50%)', pointerEvents: 'none' }} aria-hidden="true" />
          <input
            id="window-search"
            type="text"
            placeholder="Search #ID or level..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            aria-label="Search by Window ID"
            style={{
              width: '100%',
              background: 'var(--bg-panel)',
              border: '1px solid var(--border-color)',
              color: 'var(--text-primary)',
              padding: '0.375rem 2rem 0.375rem 2rem',
              borderRadius: '6px',
              fontSize: '0.8125rem',
              outline: 'none',
            }}
          />
          {hasSearch && (
            <button
              onClick={() => setSearchTerm('')}
              aria-label="Clear search"
              style={{ position: 'absolute', right: '8px', top: '50%', transform: 'translateY(-50%)', background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text-muted)', display: 'flex', padding: '2px' }}
            >
              <X size={13} />
            </button>
          )}
        </div>
      </div>

      {isEmpty ? (
        <div className="empty-state">
          <Search size={32} color="var(--text-muted)" style={{ marginBottom: '0.75rem' }} aria-hidden="true" />
          {hasSearch ? (
            <>
              <div className="empty-state-title">No risk windows found</div>
              <div className="empty-state-sub">
                No results for <strong style={{ color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>#{normalizedSearch}</strong>. Try another Window ID.
              </div>
              <button className="retry-btn" style={{ marginTop: '0.75rem', fontSize: '0.8125rem', padding: '0.375rem 1rem' }} onClick={() => setSearchTerm('')}>
                Clear Search
              </button>
            </>
          ) : (
            <>
              <div className="empty-state-title">No {activeFilter !== 'ALL' ? activeFilter : ''} risk windows found</div>
              <div className="empty-state-sub">Try selecting another risk level.</div>
            </>
          )}
        </div>
      ) : (
        <div className="table-container">
          <table className="data-table" aria-label="Risk windows">
            <thead>
              <tr>
                <th scope="col">Window ID</th>
                <th scope="col">Time (Hours)</th>
                <th scope="col">Risk Level</th>
                <th scope="col">Hybrid Risk Score</th>
                <th scope="col">Action Required</th>
                <th scope="col" aria-label="Investigate"></th>
              </tr>
            </thead>
            <tbody>
              {filteredWindows.map((w) => {
                const isSelected = w.window_id === selectedWindowId;
                return (
                  <tr
                    key={w.window_id}
                    className={isSelected ? 'selected' : ''}
                    onClick={() => onSelectWindow(w.window_id)}
                    tabIndex={0}
                    role="button"
                    aria-label={`Investigate window ${w.window_id}, risk level ${w.risk_level}`}
                    onKeyDown={(e) => e.key === 'Enter' && onSelectWindow(w.window_id)}
                  >
                    <td style={{ fontFamily: 'var(--font-mono)', fontWeight: '600' }}>#{w.window_id}</td>
                    <td>{w.time_hours.toFixed(2)}h</td>
                    <td>
                      <span className={`risk-badge ${w.risk_level.toLowerCase()}`}>{w.risk_level}</span>
                    </td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontWeight: '700', color: '#06B6D4' }}>
                      {w.hybrid_risk_score.toFixed(4)}
                    </td>
                    <td style={{ fontSize: '0.8125rem', color: 'var(--text-secondary)' }}>
                      {ACTION_LABELS[w.risk_level] ?? '—'}
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <ChevronRight size={16} color="var(--text-muted)" aria-hidden="true" />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
