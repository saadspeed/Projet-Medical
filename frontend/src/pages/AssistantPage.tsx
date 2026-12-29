import { Fragment, useState, type FormEvent } from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Clock,
  FileText,
  Info,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  Sparkles,
  User,
} from 'lucide-react';
import { AcademicBanner } from '../components/AcademicBanner';
import { ErrorAlert } from '../components/ErrorAlert';
import { SUGGESTED_RAG_QUESTIONS } from '../data/projectData';
import { cardioApi } from '../services/api';
import { ApiError, type RAGResponse, type SourceReference } from '../types/api';

interface ChatTurn {
  id: string;
  question: string;
  response?: RAGResponse;
  error?: ApiError;
  createdAt: string;
}

function renderAnswerWithCitations(
  text: string,
  sources: SourceReference[],
  onSelectReference: (refNum: number) => void
) {
  const parts = text.split(/(\[\d+\])/g);
  const availableRefs = new Set(sources.map((s) => s.reference));

  return parts.map((part, index) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (match) {
      const refNum = Number(match[1]);
      if (availableRefs.has(refNum)) {
        return (
          <button
            key={`${part}-${index}`}
            type="button"
            onClick={() => onSelectReference(refNum)}
            className="mx-0.5 inline-flex items-center rounded-md bg-[#2563EB]/10 px-1.5 py-0.5 font-mono text-xs font-semibold text-[#2563EB] transition hover:bg-[#2563EB] hover:text-white focus:outline-none focus:ring-2 focus:ring-[#2563EB]/40"
            title={`Voir la source [${refNum}]`}
          >
            [{refNum}]
          </button>
        );
      }
    }
    return <Fragment key={index}>{part}</Fragment>;
  });
}

export function AssistantPage() {
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [activeSources, setActiveSources] = useState<SourceReference[]>([]);
  const [highlightedRef, setHighlightedRef] = useState<number | null>(null);
  const [lastQuestionLabel, setLastQuestionLabel] = useState<string>('');

  const handleSelectReference = (refNum: number) => {
    setHighlightedRef(refNum);
    const el = document.getElementById(`rag-source-${refNum}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  };

  const submitQuestion = async (rawQuestion: string) => {
    const trimmed = rawQuestion.trim();
    if (trimmed.length < 3 || isLoading) return;

    const turnId = `${Date.now()}`;
    const newTurn: ChatTurn = {
      id: turnId,
      question: trimmed,
      createdAt: new Date().toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' }),
    };

    setTurns((prev) => [...prev, newTurn]);
    setInput('');
    setIsLoading(true);
    setHighlightedRef(null);

    try {
      const data = await cardioApi.askRag(trimmed);
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, response: data } : t))
      );
      setActiveSources(data.sources);
      setLastQuestionLabel(data.question);
    } catch (err) {
      const apiErr =
        err instanceof ApiError
          ? err
          : new ApiError('Erreur inattendue lors de la requête RAG.', 'server');
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, error: apiErr } : t))
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitQuestion(input);
  };

  const handleNewConversation = () => {
    setTurns([]);
    setActiveSources([]);
    setHighlightedRef(null);
    setLastQuestionLabel('');
    setInput('');
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="font-display text-2xl font-bold text-[#0F172A] sm:text-3xl">
            Assistant intelligent RAG
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Questions-réponses documentaires basées sur les 4 guides cardiovasculaires (OMS & NHLBI).
          </p>
        </div>
        <button
          type="button"
          onClick={handleNewConversation}
          disabled={isLoading || turns.length === 0}
          className="inline-flex items-center gap-2 self-start rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-[#0F172A] transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <MessageSquarePlus className="h-4 w-4 text-[#2563EB]" aria-hidden="true" />
          Nouvelle conversation
        </button>
      </div>

      <AcademicBanner compact />

      {/* No LLM memory notice */}
      <div className="flex items-start gap-2.5 rounded-xl border border-blue-200 bg-blue-50/70 px-4 py-2.5 text-xs text-slate-700">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#2563EB]" aria-hidden="true" />
        <p>
          <span className="font-semibold text-[#0F172A]">Historique visuel temporaire :</span> chaque question est
          traitée de façon indépendante par <code className="font-mono">POST /chat/ask</code> (pas de mémoire
          conversationnelle du LLM, aucune donnée conservée après rafraîchissement). Certaines réponses à des
          questions françaises peuvent être générées en anglais selon les sources.
        </p>
      </div>

      {/* Main Split Layout: Conversation + Sources Panel */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Chat Workspace */}
        <div className="flex flex-col rounded-2xl border border-slate-200 bg-white shadow-xs lg:col-span-7 xl:col-span-8">
          <div className="flex-1 space-y-5 overflow-y-auto p-4 sm:p-6" style={{ minHeight: '420px', maxHeight: '640px' }}>
            {turns.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center py-8 text-center">
                <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-[#0D9488]/10 text-[#0D9488]">
                  <Sparkles className="h-7 w-7" aria-hidden="true" />
                </div>
                <h2 className="font-display text-lg font-bold text-[#0F172A]">
                  Posez une question cardiovasculaire générale
                </h2>
                <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-500">
                  Le pipeline recherche dans 1 156 passages indexés, sélectionne les 5 meilleurs extraits via{' '}
                  <code className="font-mono">bge-reranker-v2-m3</code> et valide chaque citation.
                </p>

                <div className="mt-6 grid w-full max-w-xl gap-2 text-left sm:grid-cols-2">
                  {SUGGESTED_RAG_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => void submitQuestion(q)}
                      disabled={isLoading}
                      className="rounded-xl border border-slate-200 bg-slate-50/80 p-3 text-xs font-medium text-slate-700 transition hover:border-[#2563EB]/40 hover:bg-blue-50/50 hover:text-[#0F172A] disabled:opacity-50"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              turns.map((turn) => (
                <div key={turn.id} className="space-y-4">
                  {/* User Bubble */}
                  <div className="flex items-start justify-end gap-2.5">
                    <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-[#2563EB] px-4 py-3 text-sm text-white shadow-xs">
                      <p className="whitespace-pre-wrap leading-relaxed">{turn.question}</p>
                      <span className="mt-1 block text-right text-[10px] text-blue-100">
                        {turn.createdAt}
                      </span>
                    </div>
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-200 text-[#0F172A]">
                      <User className="h-4 w-4" aria-hidden="true" />
                    </div>
                  </div>

                  {/* Assistant Response or Error */}
                  {turn.error ? (
                    <div className="pl-10">
                      <ErrorAlert error={turn.error} onRetry={() => void submitQuestion(turn.question)} />
                    </div>
                  ) : turn.response ? (
                    <div className="flex items-start gap-2.5">
                      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#0D9488]/15 text-[#0D9488]">
                        <Bot className="h-4 w-4" aria-hidden="true" />
                      </div>
                      <div className="flex-1 space-y-3 rounded-2xl rounded-tl-sm border border-slate-200 bg-slate-50/70 p-4 text-sm text-[#0F172A]">
                        {/* Priority Security / Supported Status Banner */}
                        {!turn.response.supported ? (
                          <div
                            role="status"
                            className="flex items-start gap-2 rounded-xl border border-[#DC2626]/30 bg-red-50 px-3 py-2 text-xs text-red-950"
                          >
                            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#DC2626]" aria-hidden="true" />
                            <div>
                              <span className="font-semibold text-[#DC2626]">
                                Message de sécurité ou refus documentaire (supported = false)
                              </span>
                              <p className="mt-0.5 text-red-900">
                                Le pipeline a refusé ou limité cette réponse, ou a déclenché une alerte prioritaire.
                              </p>
                            </div>
                          </div>
                        ) : (
                          <div className="flex items-center gap-1.5 text-xs font-medium text-[#0D9488]">
                            <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                            <span>Contrôles documentaires validés (supported = true · ne garantit pas la véracité clinique)</span>
                          </div>
                        )}

                        {/* Answer Body */}
                        <div className="whitespace-pre-wrap leading-relaxed text-slate-800">
                          {renderAnswerWithCitations(
                            turn.response.answer,
                            turn.response.sources,
                            (refNum) => {
                              setActiveSources(turn.response!.sources);
                              setLastQuestionLabel(turn.response!.question);
                              handleSelectReference(refNum);
                            }
                          )}
                        </div>

                        {/* Metadata & Sources quick trigger */}
                        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/80 pt-2.5 text-xs text-slate-500">
                          <div className="flex flex-wrap items-center gap-3">
                            <span className="inline-flex items-center gap-1 font-mono">
                              <Bot className="h-3.5 w-3.5" aria-hidden="true" />
                              {turn.response.model_name}
                            </span>
                            <span className="inline-flex items-center gap-1 font-mono">
                              <Clock className="h-3.5 w-3.5" aria-hidden="true" />
                              {turn.response.response_time.toFixed(2)} s
                            </span>
                          </div>
                          {turn.response.sources.length > 0 && (
                            <button
                              type="button"
                              onClick={() => {
                                setActiveSources(turn.response!.sources);
                                setLastQuestionLabel(turn.response!.question);
                                setHighlightedRef(null);
                              }}
                              className="font-semibold text-[#2563EB] hover:underline"
                            >
                              Afficher les {turn.response.sources.length} source(s)
                            </button>
                          )}
                        </div>

                        {/* Backend Disclaimer */}
                        <p className="flex items-start gap-1.5 rounded-lg bg-amber-50/80 px-2.5 py-1.5 text-[11px] text-amber-900">
                          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" aria-hidden="true" />
                          <span>{turn.response.disclaimer}</span>
                        </p>
                      </div>
                    </div>
                  ) : null}
                </div>
              ))
            )}

            {/* Generating indicator */}
            {isLoading && (
              <div className="flex items-start gap-2.5" aria-live="polite">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#0D9488]/15 text-[#0D9488]">
                  <Bot className="h-4 w-4 animate-pulse" aria-hidden="true" />
                </div>
                <div className="flex-1 rounded-2xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600">
                  <div className="flex items-center gap-2 font-semibold text-[#0F172A]">
                    <span className="inline-block h-2.5 w-2.5 animate-ping rounded-full bg-[#0D9488]" />
                    Génération locale en cours…
                  </div>
                  <p className="mt-1">
                    Retrieval ChromaDB → Reranking BGE → Qwen2.5:7b (Ollama). Délai moyen observé : ~17 secondes.
                  </p>
                </div>
              </div>
            )}
          </div>

          {/* Input Bar */}
          <form onSubmit={handleSubmit} className="border-t border-slate-200 bg-slate-50/60 p-3 sm:p-4">
            <div className="flex gap-2">
              <label htmlFor="rag-question-input" className="sr-only">
                Votre question cardiovasculaire
              </label>
              <input
                id="rag-question-input"
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ex. : Quels sont les facteurs de risque modifiables des maladies cardiaques ?"
                minLength={3}
                maxLength={1000}
                disabled={isLoading}
                className="flex-1 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm text-[#0F172A] placeholder:text-slate-400 focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20 disabled:bg-slate-100"
              />
              <button
                type="submit"
                disabled={isLoading || input.trim().length < 3}
                className="inline-flex items-center gap-2 rounded-xl bg-[#2563EB] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Send className="h-4 w-4" aria-hidden="true" />
                <span className="hidden sm:inline">Envoyer</span>
              </button>
            </div>
            <p className="mt-1.5 text-[11px] text-slate-500">
              Minimum 3 caractères, maximum 1 000 caractères. Ne saisissez aucune donnée personnelle.
            </p>
          </form>
        </div>

        {/* Right: Sources Panel */}
        <aside
          aria-label="Sources documentaires"
          className="flex flex-col rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5 lg:col-span-5 xl:col-span-4"
        >
          <div className="mb-4 flex items-center justify-between border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2">
              <FileText className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              <h2 className="font-display text-base font-bold text-[#0F172A]">
                Sources documentaires
              </h2>
            </div>
            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-xs font-medium text-slate-700">
              {activeSources.length}
            </span>
          </div>

          {lastQuestionLabel && (
            <p className="mb-3 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600">
              <span className="font-semibold text-[#0F172A]">Question :</span> {lastQuestionLabel}
            </p>
          )}

          {activeSources.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center py-10 text-center text-xs text-slate-500">
              <FileText className="mb-2 h-8 w-8 text-slate-300" aria-hidden="true" />
              <p>
                Les extraits PDF et leurs scores de pertinence s’afficheront ici dès qu’une réponse sourcée sera
                reçue.
              </p>
            </div>
          ) : (
            <div className="space-y-3 overflow-y-auto" style={{ maxHeight: '560px' }}>
              {activeSources.map((src) => {
                const isHighlighted = highlightedRef === src.reference;
                return (
                  <div
                    key={`${src.reference}-${src.source}-${src.page}`}
                    id={`rag-source-${src.reference}`}
                    className={`rounded-xl border p-3.5 text-xs transition ${
                      isHighlighted
                        ? 'border-[#2563EB] bg-blue-50/70 ring-2 ring-[#2563EB]/20'
                        : 'border-slate-200 bg-slate-50/60'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="inline-flex items-center rounded-md bg-[#0F172A] px-2 py-0.5 font-mono text-[11px] font-semibold text-white">
                        [{src.reference}]
                      </span>
                      <span className="rounded-md bg-white px-2 py-0.5 font-mono text-[11px] font-medium text-slate-700 shadow-2xs">
                        Page {src.page}
                      </span>
                    </div>

                    <p className="mt-2 font-semibold text-[#0F172A] break-all">{src.source}</p>

                    <blockquote className="mt-2 rounded-lg border-l-2 border-[#0D9488] bg-white px-2.5 py-2 text-[11px] leading-relaxed text-slate-700">
                      “{src.excerpt}”
                    </blockquote>

                    <div className="mt-2 flex items-center justify-between font-mono text-[10px] text-slate-500">
                      <span>Distance : {src.distance.toFixed(4)}</span>
                      <span>Rerank : {src.rerank_score.toFixed(4)}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
