import { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  BookOpen,
  HeartPulse,
  Home,
  Info,
  Menu,
  MessageSquareHeart,
  X,
} from 'lucide-react';
import { cardioApi } from '../services/api';
import { ApiError } from '../types/api';
import { AcademicBanner } from './AcademicBanner';

const NAV_ITEMS = [
  { to: '/', label: 'Accueil', icon: Home, end: true },
  { to: '/assistant', label: 'Assistant RAG', icon: MessageSquareHeart },
  { to: '/analyse', label: 'Analyse ML', icon: Activity },
  { to: '/performances', label: 'Performances', icon: BarChart3 },
  { to: '/bibliotheque', label: 'Bibliothèque', icon: BookOpen },
  { to: '/a-propos', label: 'À propos', icon: Info },
];

type ApiConnectionState =
  | 'checking'
  | 'authenticated'
  | 'auth_error'
  | 'degraded'
  | 'offline';

export function Layout() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiStatus, setApiStatus] = useState<ApiConnectionState>('checking');
  const location = useLocation();

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    let active = true;
    async function checkBackendAndAuth() {
      try {
        const health = await cardioApi.getHealth();
        if (!active) return;
        if (health.status !== 'ok') {
          setApiStatus('offline');
          return;
        }
        try {
          await cardioApi.getMlMetrics();
          if (active) setApiStatus('authenticated');
        } catch (err) {
          if (!active) return;
          if (err instanceof ApiError && err.kind === 'unauthorized') {
            setApiStatus('auth_error');
          } else {
            setApiStatus('degraded');
          }
        }
      } catch {
        if (active) setApiStatus('offline');
      }
    }
    void checkBackendAndAuth();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-[#F8FAFC] text-[#0F172A]">
      {/* Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <NavLink
            to="/"
            className="flex items-center gap-2.5 rounded-xl py-1 pr-2 transition hover:opacity-90 focus:outline-none focus:ring-2 focus:ring-[#2563EB]/40"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-[#2563EB] to-[#0D9488] text-white shadow-sm">
              <HeartPulse className="h-5 w-5" aria-hidden="true" />
            </div>
            <div className="leading-tight">
              <span className="font-display text-lg font-bold tracking-tight text-[#0F172A]">
                Cardio<span className="text-[#2563EB]">AI</span>
              </span>
              <span className="block text-[11px] font-medium text-slate-500">
                Groupe 3 · Prototype académique
              </span>
            </div>
          </NavLink>

          {/* Desktop Navigation */}
          <nav className="hidden items-center gap-1 lg:flex" aria-label="Navigation principale">
            {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  `inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-sm font-medium transition ${
                    isActive
                      ? 'bg-[#2563EB]/10 text-[#2563EB]'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-[#0F172A]'
                  }`
                }
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                {label}
              </NavLink>
            ))}
          </nav>

          {/* API Health + Mobile toggle */}
          <div className="flex items-center gap-3">
            <div
              className="hidden items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium sm:inline-flex"
              title={
                apiStatus === 'authenticated'
                  ? 'Backend FastAPI joignable (/health) et authentification proxy valide (/ml/metrics).'
                  : apiStatus === 'auth_error'
                    ? 'Backend actif (/health OK), mais les endpoints protégés renvoient HTTP 401. Vérifiez CARDIO_API_KEY dans .env.'
                    : apiStatus === 'degraded'
                      ? 'Backend actif (/health OK), mais /ml/metrics est indisponible (503/500).'
                      : 'Statut de l’API FastAPI via proxy'
              }
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  apiStatus === 'authenticated'
                    ? 'bg-[#0D9488]'
                    : apiStatus === 'auth_error' || apiStatus === 'offline'
                      ? 'bg-[#DC2626]'
                      : 'animate-pulse bg-amber-500'
                }`}
              />
              <span className="text-slate-700">
                {apiStatus === 'authenticated'
                  ? 'API connectée · Auth OK'
                  : apiStatus === 'auth_error'
                    ? 'Backend actif · Clé API invalide'
                    : apiStatus === 'degraded'
                      ? 'Backend actif · Service dégradé'
                      : apiStatus === 'offline'
                        ? 'API hors ligne'
                        : 'Vérification API...'}
              </span>
            </div>

            <button
              type="button"
              onClick={() => setMobileOpen((prev) => !prev)}
              className="inline-flex items-center justify-center rounded-xl border border-slate-200 p-2 text-slate-700 hover:bg-slate-100 lg:hidden"
              aria-label={mobileOpen ? 'Fermer le menu' : 'Ouvrir le menu'}
              aria-expanded={mobileOpen}
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="border-t border-slate-200 bg-white px-4 py-3 lg:hidden">
            <nav className="grid gap-1" aria-label="Navigation mobile">
              {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={end}
                  className={({ isActive }) =>
                    `flex items-center gap-2.5 rounded-xl px-3 py-2.5 text-sm font-medium transition ${
                      isActive
                        ? 'bg-[#2563EB]/10 text-[#2563EB]'
                        : 'text-slate-700 hover:bg-slate-100'
                    }`
                  }
                >
                  <Icon className="h-4 w-4" aria-hidden="true" />
                  {label}
                </NavLink>
              ))}
            </nav>
          </div>
        )}
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
        <Outlet />
      </main>

      {/* Footer */}
      <footer className="mt-12 border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-7xl space-y-4 px-4 py-6 sm:px-6 lg:px-8">
          <AcademicBanner compact />
          <div className="flex flex-col items-start justify-between gap-2 text-xs text-slate-500 sm:flex-row sm:items-center">
            <p>
              <span className="font-semibold text-[#0F172A]">CardioAI — Groupe 3</span> · Prototype académique
              (RAG documentaire & Machine Learning UCI Cleveland).
            </p>
            <p>Usage éducatif uniquement · Aucune donnée personnelle conservée.</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
