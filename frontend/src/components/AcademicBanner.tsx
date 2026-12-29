import { AlertTriangle, ShieldAlert } from 'lucide-react';

interface AcademicBannerProps {
  compact?: boolean;
  className?: string;
}

export function AcademicBanner({ compact = false, className = '' }: AcademicBannerProps) {
  if (compact) {
    return (
      <div
        role="note"
        aria-label="Avertissement académique"
        className={`flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50/90 px-3.5 py-2.5 text-xs text-amber-950 ${className}`}
      >
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
        <p className="leading-relaxed">
          <span className="font-semibold">Prototype académique — Aucune validation clinique.</span>{' '}
          Ne saisissez aucune donnée personnelle de santé. Les résultats ne constituent pas un diagnostic médical.
        </p>
      </div>
    );
  }

  return (
    <div
      role="region"
      aria-label="Avertissement médical et académique"
      className={`rounded-2xl border border-[#DC2626]/25 bg-red-50/80 p-4 text-sm text-[#0F172A] shadow-xs ${className}`}
    >
      <div className="flex items-start gap-3">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#DC2626]/10 text-[#DC2626]">
          <ShieldAlert className="h-5 w-5" aria-hidden="true" />
        </div>
        <div className="space-y-1">
          <p className="font-semibold text-[#DC2626]">
            Avertissement important — Prototype académique exclusivement
          </p>
          <p className="leading-relaxed text-slate-700">
            CardioAI (Groupe 3) est un prototype éducatif sans validation clinique. Il ne constitue ni un dispositif
            médical ni un outil de diagnostic, et ne remplace en aucun cas un médecin.{' '}
            <span className="font-medium text-[#0F172A]">
              Ne saisissez aucune donnée personnelle ou confidentielle de santé.
            </span>
          </p>
        </div>
      </div>
    </div>
  );
}
