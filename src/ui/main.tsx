import './agent';
import '@ui-sdk/core/web.css';
import './styles.css';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import type { TtsHost } from '../contract';
import { App } from './App';

export function mount(props: { getHost: () => Promise<TtsHost>; webmcp: Promise<string | null> }) {
  const el = document.getElementById('root')!;
  createRoot(el).render(<StrictMode><App {...props} /></StrictMode>);
}
