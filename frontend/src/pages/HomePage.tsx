import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  Cpu,
  Database,
  FileCheck2,
  MessageSquareHeart,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { AcademicBanner } from '../components/AcademicBanner';
import { CardioIllustration } from '../components/CardioIllustration';

const FEATURES = [
  {
    icon: MessageSquareHeart,
    title: 'RAG documentaire sourcé',
    description:
      'Recherche sémantique dans 4 PDF de référence (1 156 chunks), reranking BGE et validation programmatique des citations.',
    accent: 'text-[#0D9488] bg-[#0D9488]/10',
  },
  {
    icon: Activity,
    title: 'Classification ML expérimentale',
    description:
      'Régression Logistique L1 entraînée sur UCI Heart Disease Cleveland (303 observations, 13 variables, seuil 0.45).',
    accent: 'text-[#2563EB] bg-[#2563EB]/10',
  },
  {
    icon: ShieldCheck,
    title: 'Garde-fous & transparence',
    description:
      'Refus des questions hors corpus, interdiction des prescriptions personnalisées et affichage explicite des limites.',
    accent: 'text-[#0F172A] bg-slate-200/70',
  },
  {
    icon: FileCheck2,
    title: 'Traçabilité analytique',
    description:
      'Suivi des expériences via MLflow & Databricks, versionnement local DVC et métriques vérifiables en direct.',
    accent: 'text-[#2563EB] bg-[#2563EB]/10',
  },
];

const TECH_STACK = [
  { name: 'React & TypeScript', category: 'Frontend' },
  { name: 'FastAPI & Pydantic', category: 'Backend API' },
  { name: 'ChromaDB & BGE-M3', category: 'Retrieval & Rerank' },
  { name: 'Ollama · Qwen2.5:7b', category: 'LLM Local' },
  { name: 'Scikit-learn', category: 'Machine Learning' },
  { name: 'MLflow & DVC', category: 'MLOps' },
];

export function HomePage() {
  return (
    <div className="space-y-12">
      {/* Hero Section */}
      <section className="relative overflow-hidden rounded-3xl border border-slate-200/80 bg-white p-6 shadow-sm sm:p-10 lg:p-12">
        <div className="grid items-center gap-10 lg:grid-cols-12">
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4 }}
            className="space-y-6 lg:col-span-7"
          >
            <div className="inline-flex items-center gap-2 rounded-full border border-[#2563EB]/20 bg-[#2563EB]/5 px-3.5 py-1.5 text-xs font-semibold text-[#2563EB]">
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              Projet Académique · CardioAI — Groupe 3
            </div>

            <h1 className="font-display text-3xl font-extrabold tracking-tight text-[#0F172A] sm:text-4xl lg:text-5xl">
              Information cardiovasculaire sourcée &{' '}
              <span className="bg-gradient-to-r from-[#2563EB] to-[#0D9488] bg-clip-text text-transparent">
                analyse expérimentale
              </span>
            </h1>

            <p className="max-w-2xl text-base leading-relaxed text-slate-600 sm:text-lg">
              CardioAI combine un assistant conversationnel documentaire (RAG) spécialisé dans la prévention
              cardiovasculaire et un module expérimental de Machine Learning basé sur le dataset académique UCI Heart
              Disease Cleveland.
            </p>

            <div className="flex flex-wrap gap-3 pt-1">
              <Link
                to="/assistant"
                className="inline-flex items-center gap-2 rounded-xl bg-[#2563EB] px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-[#2563EB]/40"
              >
                <MessageSquareHeart className="h-4 w-4" aria-hidden="true" />
                Ouvrir l’Assistant RAG
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </Link>
              <Link
                to="/analyse"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-5 py-3 text-sm font-semibold text-[#0F172A] transition hover:border-[#0D9488] hover:text-[#0D9488] focus:outline-none focus:ring-2 focus:ring-[#0D9488]/30"
              >
                <Activity className="h-4 w-4" aria-hidden="true" />
                Tester l’Analyse ML
              </Link>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.97 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.45, delay: 0.08 }}
            className="lg:col-span-5"
          >
            <CardioIllustration />
          </motion.div>
        </div>
      </section>

      {/* Permanent Academic Warning */}
      <AcademicBanner />

      {/* Two Core Modules */}
      <section className="space-y-5">
        <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-end">
          <div>
            <h2 className="font-display text-2xl font-bold text-[#0F172A]">Deux modules complémentaires</h2>
            <p className="text-sm text-slate-600">
              Le module RAG constitue la priorité fonctionnelle du projet CardioAI.
            </p>
          </div>
          <Link
            to="/performances"
            className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#2563EB] hover:underline"
          >
            Voir les métriques ML
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </Link>
        </div>

        <div className="grid gap-6 md:grid-cols-2">
          {/* RAG Card */}
          <div className="flex flex-col justify-between rounded-2xl border border-[#0D9488]/25 bg-white p-6 shadow-xs transition hover:shadow-md">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#0D9488]/10 px-3 py-1 text-xs font-semibold text-[#0D9488]">
                  Module prioritaire
                </span>
                <Database className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              </div>
              <h3 className="font-display text-xl font-bold text-[#0F172A]">
                Assistant Documentaire (RAG)
              </h3>
              <p className="text-sm leading-relaxed text-slate-600">
                Posez vos questions sur la prévention et les maladies cardiovasculaires. Le pipeline extrait les
                passages pertinents de 4 documents OMS et NHLBI (145 pages), les réordonne avec{' '}
                <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">BAAI/bge-reranker-v2-m3</code> et
                génère une réponse structurée avec citations vérifiées.
              </p>
            </div>
            <div className="mt-6 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-4">
              <Link
                to="/assistant"
                className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#0D9488] hover:underline"
              >
                Accéder au chat RAG
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </Link>
              <Link
                to="/bibliotheque"
                className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-[#0F172A]"
              >
                <BookOpen className="h-4 w-4" aria-hidden="true" />
                Explorer les 4 PDF
              </Link>
            </div>
          </div>

          {/* ML Card */}
          <div className="flex flex-col justify-between rounded-2xl border border-[#2563EB]/25 bg-white p-6 shadow-xs transition hover:shadow-md">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#2563EB]/10 px-3 py-1 text-xs font-semibold text-[#2563EB]">
                  Classification expérimentale
                </span>
                <Cpu className="h-5 w-5 text-[#2563EB]" aria-hidden="true" />
              </div>
              <h3 className="font-display text-xl font-bold text-[#0F172A]">
                Analyse Cardiovasculaire (ML)
              </h3>
              <p className="text-sm leading-relaxed text-slate-600">
                Testez le modèle final <span className="font-medium text-[#0F172A]">Logistic Regression (L1)</span> sur
                les 13 variables du dataset UCI Cleveland. Visualisez la classification expérimentale et le score
                produit par le modèle par rapport au seuil de décision (<code className="font-mono text-xs">0.45</code>).
              </p>
            </div>
            <div className="mt-6 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-4">
              <Link
                to="/analyse"
                className="inline-flex items-center gap-1.5 text-sm font-semibold text-[#2563EB] hover:underline"
              >
                Ouvrir le formulaire ML
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </Link>
              <Link
                to="/performances"
                className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-[#0F172A]"
              >
                <BarChart3 className="h-4 w-4" aria-hidden="true" />
                Comparer les 5 modèles
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Key Features */}
      <section className="space-y-5">
        <h2 className="font-display text-2xl font-bold text-[#0F172A]">Fonctionnalités principales</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map(({ icon: Icon, title, description, accent }) => (
            <div key={title} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className={`mb-3 inline-flex h-10 w-10 items-center justify-center rounded-xl ${accent}`}>
                <Icon className="h-5 w-5" aria-hidden="true" />
              </div>
              <h3 className="font-display text-base font-bold text-[#0F172A]">{title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Tech Stack */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="font-display text-lg font-bold text-[#0F172A]">Technologies mobilisées</h2>
            <p className="text-xs text-slate-600">
              Architecture modulaire locale connectée à l’API FastAPI v0.3.0 via proxy sécurisé.
            </p>
          </div>
          <Link
            to="/a-propos"
            className="text-xs font-semibold text-[#2563EB] hover:underline"
          >
            Découvrir l’architecture et l’équipe →
          </Link>
        </div>
        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {TECH_STACK.map((tech) => (
            <div
              key={tech.name}
              className="rounded-xl border border-slate-100 bg-slate-50 px-3 py-2.5 text-center"
            >
              <p className="text-[11px] font-medium text-slate-500">{tech.category}</p>
              <p className="mt-0.5 text-xs font-semibold text-[#0F172A]">{tech.name}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
