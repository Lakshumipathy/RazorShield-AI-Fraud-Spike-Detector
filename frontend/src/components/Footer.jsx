import React from 'react';
import { Shield } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="footer-container">
      <div className="footer-content">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: '600', color: 'var(--text-secondary)' }}>
          <Shield size={16} color="#3B82F6" />
          <span>RazorShield AI — Fraud-Spike Detection & Investigation Assistant</span>
        </div>
        <div className="footer-subtitle">
          Defense-Only Fraud Risk Management System | Built for Razorpay AI Buildathon Track 02
        </div>
      </div>
    </footer>
  );
}
