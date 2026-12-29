import { AlertTriangle, Cpu, Database, GitBranch, ShieldAlert, Users } from 'lucide-react';
import { AcademicBanner } from '../components/AcademicBanner';
import { KNOWN_LIMITS, RAG_PIPELINE_CONFIG, TEAM_MEMBERS } from '../data/projectData';

export function AboutPage() {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-display text-2xl font-bold text-[#0F172A] sm:text-3xl">
          À propos de CardioAI — Groupe 3
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Objectifs académiques, équipe projet, architecture technique et limites connues.
        </p>
      </div>

      <AcademicBanner />

      {/* Project & Objectives */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <h2 className="font-display text-xl font-bold text-[#0F172A]">Objectifs académiques</h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          CardioAI est un projet universitaire réalisé par le <span className="font-semibold text-[#0F172A]">Groupe 3</span>.
          Il vise à concevoir, évaluer et intégrer de bout en bout deux approches complémentaires d’intelligence
          artificielle appliquées au domaine cardiovasculaire : un système RAG documentaire sourcé (prioritaire) et une
          chaîne complète de Machine Learning supervisé avec suivi MLOps.
        </p>
      </section>

      {/* Team */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <Users className="h-5 w-5 text-[#2563EB]" aria-hidden="true" />
          <h2 className="font-display text-xl font-bold text-[#0F172A]">Équipe — Groupe 3</h2>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {TEAM_MEMBERS.map((member) => (
            <div key={member.name} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-[#2563EB] to-[#0D9488] font-display text-base font-bold text-white">
                {member.name[0]}
              </div>
              <h3 className="font-display text-base font-bold text-[#0F172A]">{member.name}</h3>
              <p className="text-xs font-semibold text-[#2563EB]">{member.role}</p>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">{member.focus}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Technical Architecture: RAG & ML */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="mb-3 flex items-center gap-2">
            <Database className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            <h2 className="font-display text-lg font-bold text-[#0F172A]">Fonctionnement du RAG</h2>
          </div>
          <p className="mb-3 text-xs leading-relaxed text-slate-600">
            Pipeline : PDF → PyMuPDF → Chunking ({RAG_PIPELINE_CONFIG.chunkSizeTokens} tokens) → Embeddings (
            <code className="font-mono">{RAG_PIPELINE_CONFIG.embeddingModel}</code>) → ChromaDB (
            {RAG_PIPELINE_CONFIG.retrievalCandidates} candidats) → Reranking (<code className="font-mono">{RAG_PIPELINE_CONFIG.reranker}</code>, Top {RAG_PIPELINE_CONFIG.topK}) →{' '}
            {RAG_PIPELINE_CONFIG.llm} → Validation JSON des citations.
          </p>
          <p className="text-xs text-slate-500">
            Temps de réponse moyen observé lors de l’évaluation : ~{RAG_PIPELINE_CONFIG.avgObservedLatencySec} s.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="mb-3 flex items-center gap-2">
            <Cpu className="h-5 w-5 text-[#2563EB]" aria-hidden="true" />
            <h2 className="font-display text-lg font-bold text-[#0F172A]">Fonctionnement du ML</h2>
          </div>
          <p className="mb-3 text-xs leading-relaxed text-slate-600">
            Dataset UCI Heart Disease Cleveland (303 observations, 13 variables explicatives, split 242 / 61). Cinq
            algorithmes comparés en validation croisée 5-folds. Le modèle retenu est une Régression Logistique (L1,
            C=1.0, liblinear, seuil 0.45), exportée dans <code className="font-mono">models/cardio_model_final.joblib</code>.
          </p>
          <p className="inline-flex items-center gap-1.5 text-xs text-slate-500">
            <GitBranch className="h-3.5 w-3.5" aria-hidden="true" />
            API FastAPI v0.3.0 protégée par clé API côté serveur proxy.
          </p>
        </div>
      </section>

      {/* Transparent Limits */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="rounded-2xl border border-[#DC2626]/25 bg-red-50/50 p-6 shadow-xs">
          <div className="mb-3 flex items-center gap-2">
            <ShieldAlert className="h-5 w-5 text-[#DC2626]" aria-hidden="true" />
            <h2 className="font-display text-lg font-bold text-[#0F172A]">Limites connues du RAG</h2>
          </div>
          <ul className="space-y-2 text-xs leading-relaxed text-slate-700">
            {KNOWN_LIMITS.rag.map((item) => (
              <li key={item} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#DC2626]" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="rounded-2xl border border-amber-200 bg-amber-50/50 p-6 shadow-xs">
          <div className="mb-3 flex items-center gap-2">
            <AlertTriangle className="h-5 w-5 text-amber-700" aria-hidden="true" />
            <h2 className="font-display text-lg font-bold text-[#0F172A]">Limites connues du ML</h2>
          </div>
          <ul className="space-y-2 text-xs leading-relaxed text-slate-700">
            {KNOWN_LIMITS.ml.map((item) => (
              <li key={item} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-600" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>
      </section>
    </div>
  );
}
