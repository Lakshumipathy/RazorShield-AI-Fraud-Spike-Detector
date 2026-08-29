/**
 * RazorShield AI -- Frontend API Service
 * Handles HTTP requests to the FastAPI backend service.
 */

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

async function handleResponse(response) {
  if (!response.ok) {
    const errorText = await response.text();
    let errorMessage = `HTTP Error ${response.status}: ${response.statusText}`;
    try {
      const errJson = JSON.parse(errorText);
      if (errJson.detail) {
        errorMessage = errJson.detail;
      }
    } catch {
      // Ignore JSON parse error
    }
    throw new Error(errorMessage);
  }
  return response.json();
}

/**
 * Health check endpoint
 * GET /health
 */
export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/health`);
  return handleResponse(res);
}

/**
 * Aggregated summary breakdown
 * GET /api/summary
 */
export async function fetchSummary() {
  const res = await fetch(`${API_BASE_URL}/api/summary`);
  return handleResponse(res);
}

/**
 * List all time windows, optionally filtered by risk_level
 * GET /api/windows?risk_level=...
 */
export async function fetchWindows(riskLevel = null) {
  let url = `${API_BASE_URL}/api/windows`;
  if (riskLevel && riskLevel.toUpperCase() !== 'ALL') {
    url += `?risk_level=${encodeURIComponent(riskLevel.toUpperCase())}`;
  }
  const res = await fetch(url);
  return handleResponse(res);
}

/**
 * Detailed investigation report for a specific window
 * GET /api/windows/{window_id}
 */
export async function fetchWindowInvestigation(windowId) {
  const res = await fetch(`${API_BASE_URL}/api/windows/${windowId}`);
  return handleResponse(res);
}
