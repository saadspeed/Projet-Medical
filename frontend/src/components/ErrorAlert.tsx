import { ApiError } from '../types/api';
import { AlertCircle, KeyRound, RefreshCw, ServerCrash, WifiOff } from 'lucide-react';

interface ErrorAlertProps {
  error: ApiError | string;
  onRetry?: () => void;
}

export function ErrorAlert({ error, onRetry }: ErrorAlertProps) {
  const apiErr =
    error instanceof ApiError
      ? error
      : new ApiError(typeof error === 'string' ? error : 'Une erreur est survenue.', 'server');

  const Icon =
    apiErr.kind === 'unauthorized'
      ? KeyRound
      : apiErr.kind === 'network' || apiErr.kind === 'timeout'
        ? WifiOff
        : apiErr.kind === 'unavailable'
          ? ServerCrash
          : AlertCircle;

  return (
    <div
      role="alert"
      className="rounded-2xl border border-[#DC2626]/30 bg-red-50 p-4 text-sm text-red-950 shadow-xs"
    >
      <div className="flex items-start gap-3">
        <Icon className="mt-0.5 h-5 w-5 shrink-0 text-[#DC2626]" aria-hidden="true" />
        <div className="flex-1 space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <p className="font-semibold text-[#DC2626]">
              {apiErr.status ? `Erreur HTTP ${apiErr.status}` : 'Erreur de communication'}
            </p>
          </div>
          <p className="leading-relaxed text-red-900">{apiErr.message}</p>
          {apiErr.detail && (
            <p className="rounded-lg bg-white/80 px-2.5 py-1.5 font-mono text-xs text-red-800">
              {apiErr.detail}
            </p>
          )}
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="mt-2 inline-flex items-center gap-1.5 rounded-lg bg-[#DC2626] px-3 py-1.5 text-xs font-medium text-white transition hover:bg-red-700 focus:outline-none focus:ring-2 focus:ring-[#DC2626]/40"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Réessayer
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
