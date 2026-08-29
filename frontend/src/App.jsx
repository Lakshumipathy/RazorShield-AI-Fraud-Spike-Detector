import React, { useState, useEffect, useCallback, useRef } from 'react';
import Header from './components/Header';
import SummaryCards from './components/SummaryCards';
import RiskDistribution from './components/RiskDistribution';
import RiskTimeline from './components/RiskTimeline';
import RiskTable from './components/RiskTable';
import InvestigationPanel from './components/InvestigationPanel';
import LoadingState from './components/LoadingState';
import ErrorState from './components/ErrorState';
import Footer from './components/Footer';

import {
  fetchHealth,
  fetchSummary,
  fetchWindows,
  fetchWindowInvestigation
} from './services/api';

export default function App() {
  const [isOnline, setIsOnline] = useState(false);
  const [summary, setSummary] = useState(null);
  const [windows, setWindows] = useState([]);
  const [activeFilter, setActiveFilter] = useState('ALL');
  const [selectedWindowId, setSelectedWindowId] = useState(null);
  const [investigation, setInvestigation] = useState(null);

  const [isLoading, setIsLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [isInvestigating, setIsInvestigating] = useState(false);
  const [error, setError] = useState(null);
  const [investigationError, setInvestigationError] = useState(null);

  // Track if initial auto-select has happened
  const hasAutoSelected = useRef(false);

  const loadData = useCallback(async (isRefresh = false) => {
    if (isRefresh) {
      setIsRefreshing(true);
    } else {
      setIsLoading(true);
    }
    setError(null);
    try {
      await fetchHealth();
      setIsOnline(true);

      const [sumData, winData] = await Promise.all([
        fetchSummary(),
        fetchWindows(activeFilter)
      ]);

      setSummary(sumData);
      setWindows(winData);

      if (!hasAutoSelected.current && sumData.highest_risk_window && sumData.highest_risk_window.window_id != null) {
        hasAutoSelected.current = true;
        handleSelectWindow(sumData.highest_risk_window.window_id);
      }
    } catch (err) {
      console.error('API Load Error:', err);
      setIsOnline(false);
      setError(err.message || 'Failed to connect to RazorShield AI backend.');
    } finally {
      setIsLoading(false);
      setIsRefreshing(false);
    }
  }, [activeFilter]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleRefresh = useCallback(() => loadData(true), [loadData]);

  const handleFilterChange = async (filterLevel) => {
    setActiveFilter(filterLevel);
    try {
      const winData = await fetchWindows(filterLevel);
      setWindows(winData);
    } catch (err) {
      console.error('Filter load error:', err);
    }
  };

  const handleSelectWindow = async (windowId) => {
    setSelectedWindowId(windowId);
    setIsInvestigating(true);
    setInvestigationError(null);
    setInvestigation(null);

    try {
      const report = await fetchWindowInvestigation(windowId);
      setInvestigation(report);
    } catch (err) {
      console.error(`Error loading window ${windowId}:`, err);
      setInvestigationError(err.message || `Failed to investigate window ${windowId}`);
    } finally {
      setIsInvestigating(false);
    }
  };

  const handleCloseInvestigation = () => {
    setSelectedWindowId(null);
    setInvestigation(null);
  };

  return (
    <div className="app-container">
      <Header isOnline={isOnline} onRefresh={handleRefresh} isRefreshing={isRefreshing} />

      {isLoading ? (
        <LoadingState message="Analyzing fraud-spike risk windows..." />
      ) : error ? (
        <ErrorState error={error} onRetry={() => loadData()} />
      ) : (
        <>
          <SummaryCards summary={summary} />

          <div className="charts-grid">
            <RiskDistribution summary={summary} />
            <RiskTimeline
              windows={windows}
              onSelectWindow={handleSelectWindow}
              selectedWindowId={selectedWindowId}
            />
          </div>

          <div className={`main-content-layout ${selectedWindowId ? 'has-panel' : ''}`}>
            <RiskTable
              windows={windows}
              selectedWindowId={selectedWindowId}
              onSelectWindow={handleSelectWindow}
              activeFilter={activeFilter}
              onFilterChange={handleFilterChange}
            />

            <InvestigationPanel
              investigation={investigation}
              onClose={handleCloseInvestigation}
              isLoading={isInvestigating}
              error={investigationError}
              isOpen={!!selectedWindowId}
            />
          </div>
        </>
      )}

      <Footer />
    </div>
  );
}
