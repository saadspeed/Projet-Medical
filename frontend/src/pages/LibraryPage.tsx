import { BookOpen, Building2, Calendar, FileText, Layers } from 'lucide-react';
import { AcademicBanner } from '../components/AcademicBanner';
import { DOCUMENT_CORPUS, RAG_PIPELINE_CONFIG } from '../data/projectData';

export function LibraryPage() {
  return (
    <div className="space-y-8">
      {/* Header */}
      <div>
        <h1 className="font-display text-2xl font-bold text-[#0F172A] sm:text-3xl">
          Bibliothèque documentaire du RAG
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Présentation des 4 documents PDF officiels indexés dans la base vectorielle ChromaDB.
        </p>
      </div>

      <AcademicBanner compact />

      {/* Corpus Summary */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Documents indexés</p>
          <p className="mt-1 font-mono text-2xl font-bold text-[#0F172A]">
            {RAG_PIPELINE_CONFIG.documentsCount} PDF
          </p>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Volume total</p>
          <p className="mt-1 font-mono text-2xl font-bold text-[#0F172A]">
            {RAG_PIPELINE_CONFIG.totalPages} pages
          </p>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Chunks vectorisés</p>
          <p className="mt-1 font-mono text-2xl font-bold text-[#0D9488]">
            {RAG_PIPELINE_CONFIG.indexedChunks}
          </p>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Découpage</p>
          <p className="mt-1 font-mono text-lg font-bold text-[#0F172A]">
            {RAG_PIPELINE_CONFIG.chunkSizeTokens} tok. (overlap {RAG_PIPELINE_CONFIG.chunkOverlapTokens})
          </p>
        </div>
      </div>

      {/* Document Cards */}
      <div className="grid gap-6 md:grid-cols-2">
        {DOCUMENT_CORPUS.map((doc) => (
          <article
            key={doc.filename}
            className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-6 shadow-xs transition hover:shadow-md"
          >
            <div className="space-y-4">
              <div className="flex items-start justify-between gap-3">
                <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-[#2563EB]/10 text-[#2563EB]">
                  <FileText className="h-5 w-5" aria-hidden="true" />
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded-full bg-slate-100 px-2.5 py-1 font-mono text-xs font-semibold text-[#0F172A]">
                    {doc.pages} pages
                  </span>
                  <span className="rounded-full bg-[#0D9488]/10 px-2.5 py-1 text-xs font-medium text-[#0D9488]">
                    {doc.language}
                  </span>
                </div>
              </div>

              <div>
                <h2 className="font-display text-lg font-bold leading-snug text-[#0F172A]">
                  {doc.title}
                </h2>
                <p className="mt-1 font-mono text-xs text-slate-500 break-all">{doc.filename}</p>
              </div>

              <div className="flex flex-wrap gap-4 text-xs text-slate-600">
                <span className="inline-flex items-center gap-1.5">
                  <Building2 className="h-3.5 w-3.5 text-[#2563EB]" aria-hidden="true" />
                  {doc.organization}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <Calendar className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                  Publication : {doc.publicationYear}
                </span>
              </div>

              <p className="text-sm leading-relaxed text-slate-600">{doc.description}</p>

              <div className="rounded-xl border border-slate-100 bg-slate-50 p-3 text-xs text-slate-700">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#0F172A]">
                  <Layers className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                  Rôle dans le pipeline RAG :
                </span>
                <p className="mt-1 leading-relaxed">{doc.ragRole}</p>
              </div>
            </div>

            <div className="mt-5 flex flex-wrap gap-1.5 border-t border-slate-100 pt-4">
              {doc.topics.map((topic) => (
                <span
                  key={topic}
                  className="rounded-lg bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-slate-700"
                >
                  {topic}
                </span>
              ))}
            </div>
          </article>
        ))}
      </div>

      {/* Indexing note */}
      <div className="flex items-start gap-3 rounded-2xl border border-slate-200 bg-white p-5 text-xs text-slate-600">
        <BookOpen className="mt-0.5 h-5 w-5 shrink-0 text-[#2563EB]" aria-hidden="true" />
        <p className="leading-relaxed">
          Ces documents sont stockés localement dans <code className="font-mono">data/documents/</code>, extraits avec
          PyMuPDF, vectorisés avec <code className="font-mono">{RAG_PIPELINE_CONFIG.embeddingModel}</code> (dimension{' '}
          {RAG_PIPELINE_CONFIG.embeddingDimension}) et indexés dans {RAG_PIPELINE_CONFIG.vectorStore}. Aucun lien de
          téléchargement externe n’est exposé par l’application.
        </p>
      </div>
    </div>
  );
}
