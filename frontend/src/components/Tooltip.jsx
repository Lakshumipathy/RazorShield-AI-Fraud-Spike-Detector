import React, { useState } from 'react';
import { Info } from 'lucide-react';

export default function Tooltip({ text, children }) {
  const [isVisible, setIsVisible] = useState(false);

  return (
    <div
      className="tooltip-container"
      onMouseEnter={() => setIsVisible(true)}
      onMouseLeave={() => setIsVisible(false)}
      onFocus={() => setIsVisible(true)}
      onBlur={() => setIsVisible(false)}
      style={{ position: 'relative', display: 'inline-flex', alignItems: 'center', gap: '0.25rem', cursor: 'help' }}
    >
      {children}
      <Info size={13} style={{ color: 'var(--text-muted)', flexShrink: 0 }} aria-hidden="true" />
      {isVisible && (
        <div
          role="tooltip"
          className="tooltip-bubble"
          style={{
            position: 'absolute',
            bottom: '125%',
            left: '50%',
            transform: 'translateX(-50%)',
            background: '#1E293B',
            border: '1px solid #334155',
            color: '#F8FAFC',
            padding: '0.5rem 0.75rem',
            borderRadius: '6px',
            fontSize: '0.75rem',
            lineHeight: '1.4',
            whiteSpace: 'normal',
            maxWidth: '220px',
            width: 'max-content',
            zIndex: 100,
            boxShadow: '0 10px 15px -3px rgba(0, 0, 0, 0.5)',
            pointerEvents: 'none',
          }}
        >
          {text}
        </div>
      )}
    </div>
  );
}
