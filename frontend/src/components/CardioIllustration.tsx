export function CardioIllustration() {
  return (
    <div className="relative mx-auto w-full max-w-md select-none" aria-hidden="true">
      <div className="absolute -inset-4 rounded-3xl bg-gradient-to-tr from-[#2563EB]/20 via-[#0D9488]/15 to-transparent blur-2xl" />
      <div className="relative overflow-hidden rounded-3xl border border-slate-200/80 bg-[#0F172A] p-6 text-white shadow-2xl">
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="relative flex h-2.5 w-2.5">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#0D9488] opacity-75" />
              <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-[#0D9488]" />
            </span>
            <span className="font-mono text-xs tracking-wider text-slate-300">
              CARDIOAI // PROTOTYPE v0.3.0
            </span>
          </div>
          <span className="rounded-full bg-white/10 px-2.5 py-0.5 font-mono text-[11px] text-teal-300">
            RAG + ML
          </span>
        </div>

        {/* Stylized ECG & Heart SVG */}
        <div className="my-4 rounded-2xl border border-white/10 bg-slate-900/80 p-4">
          <svg
            viewBox="0 0 360 120"
            className="h-28 w-full"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
          >
            <defs>
              <linearGradient id="ecgGrad" x1="0" y1="0" x2="360" y2="0" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stopColor="#2563EB" />
                <stop offset="55%" stopColor="#0D9488" />
                <stop offset="100%" stopColor="#38BDF8" />
              </linearGradient>
            </defs>
            {/* Subtle grid */}
            <path
              d="M0 30H360 M0 60H360 M0 90H360 M60 0V120 M120 0V120 M180 0V120 M240 0V120 M300 0V120"
              stroke="rgba(148, 163, 184, 0.12)"
              strokeWidth="1"
            />
            {/* ECG waveform */}
            <path
              d="M 10 68 L 75 68 L 88 58 L 100 68 L 116 68 L 126 84 L 142 22 L 158 96 L 172 62 L 188 68 L 220 68 L 236 52 L 252 68 L 350 68"
              stroke="url(#ecgGrad)"
              strokeWidth="3"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="animate-ecg"
            />
          </svg>
        </div>

        {/* Two module telemetry pills */}
        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-xl border border-white/10 bg-white/5 p-3">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              RAG Documentaire
            </p>
            <p className="mt-1 font-mono text-lg font-semibold text-white">1 156 chunks</p>
            <p className="text-xs text-teal-300">4 PDF · Qwen2.5:7b</p>
          </div>
          <div className="rounded-xl border border-white/10 bg-white/5 p-3">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Modèle ML (Test)
            </p>
            <p className="mt-1 font-mono text-lg font-semibold text-white">95.89 % AUC</p>
            <p className="text-xs text-blue-300">Logistic Regression</p>
          </div>
        </div>
      </div>
    </div>
  );
}
