// Simple line icons (24x24, stroke = currentColor).
const P = { fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };

export const Icon = {
  list: () => <svg viewBox="0 0 24 24" {...P}><path d="M8 6h12M8 12h12M8 18h12M4 6h.01M4 12h.01M4 18h.01" /></svg>,
  users: () => <svg viewBox="0 0 24 24" {...P}><circle cx="9" cy="8" r="3.2" /><path d="M3 19c.8-3.2 3.2-5 6-5s5.2 1.8 6 5" /><path d="M16 5.2a3 3 0 0 1 0 5.6M18 14.4c1.6.7 2.6 2.3 3 4.6" /></svg>,
  ecg: () => <svg viewBox="0 0 24 24" {...P}><path d="M2 12h4l2-5 3 10 3-8 2 3h6" /></svg>,
  xray: () => <svg viewBox="0 0 24 24" {...P}><rect x="3" y="3" width="18" height="18" rx="3" /><path d="M12 6v12M8 8.5c1.5.8 2.5.8 4 0M8 11.5c1.5.8 2.5.8 4 0M8 14.5c1.5.8 2.5.8 4 0M16 8.5c-1.5.8-2.5.8-4 0M16 11.5c-1.5.8-2.5.8-4 0M16 14.5c-1.5.8-2.5.8-4 0" /></svg>,
  body: () => <svg viewBox="0 0 24 24" {...P}><circle cx="12" cy="4.5" r="2" /><path d="M8 9h8l-1 6h-6zM9.5 15l-1 6M14.5 15l1 6M8 9l-3 5M16 9l3 5" /></svg>,
  pulse: () => <svg viewBox="0 0 24 24" {...P}><path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z" /><path d="M7 11h2.5l1-2 2 4 1-2H17" /></svg>,
  chart: () => <svg viewBox="0 0 24 24" {...P}><path d="M4 20V4M4 20h16M8 16v-4M12 16V8M16 16v-6" /></svg>,
  shield: () => <svg viewBox="0 0 24 24" {...P}><path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6z" /><path d="M9 12l2 2 4-4" /></svg>,
  moon: () => <svg viewBox="0 0 24 24" {...P}><path d="M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z" /></svg>,
};
