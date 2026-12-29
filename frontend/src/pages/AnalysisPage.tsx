import { useState, type FormEvent } from 'react';
import {
  Activity,
  AlertTriangle,
  FlaskConical,
  Info,
  RotateCcw,
  Sparkles,
} from 'lucide-react';
import { AcademicBanner } from '../components/AcademicBanner';
import { ErrorAlert } from '../components/ErrorAlert';
import { FICTIVE_ML_EXAMPLE } from '../data/projectData';
import { cardioApi } from '../services/api';
import { ApiError, type PredictionRequest, type PredictionResponse } from '../types/api';

type FormValues = {
  [K in keyof PredictionRequest]: string;
};

const EMPTY_FORM: FormValues = {
  age: '',
  sex: '1',
  cp: '4',
  trestbps: '',
  chol: '',
  fbs: '0',
  restecg: '0',
  thalach: '',
  exang: '0',
  oldpeak: '',
  slope: '2',
  ca: '0',
  thal: '3',
};

function toFormValues(data: PredictionRequest): FormValues {
  return {
    age: String(data.age),
    sex: String(data.sex),
    cp: String(data.cp),
    trestbps: String(data.trestbps),
    chol: String(data.chol),
    fbs: String(data.fbs),
    restecg: String(data.restecg),
    thalach: String(data.thalach),
    exang: String(data.exang),
    oldpeak: String(data.oldpeak),
    slope: String(data.slope),
    ca: String(data.ca),
    thal: String(data.thal),
  };
}

export function AnalysisPage() {
  const [form, setForm] = useState<FormValues>(EMPTY_FORM);
  const [fieldErrors, setFieldErrors] = useState<Partial<Record<keyof PredictionRequest, string>>>({});
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [apiError, setApiError] = useState<ApiError | null>(null);

  const updateField = (key: keyof PredictionRequest, value: string) => {
    setForm((prev) => ({ ...prev, [key]: value }));
    setFieldErrors((prev) => ({ ...prev, [key]: undefined }));
  };

  const validateAndBuildPayload = (): PredictionRequest | null => {
    const errors: Partial<Record<keyof PredictionRequest, string>> = {};

    const age = Number(form.age);
    if (!form.age.trim() || !Number.isFinite(age) || age <= 0 || age > 120) {
      errors.age = 'Âge requis (> 0 et ≤ 120).';
    }

    const trestbps = Number(form.trestbps);
    if (!form.trestbps.trim() || !Number.isFinite(trestbps) || trestbps <= 0) {
      errors.trestbps = 'Tension artérielle requise (> 0 mm Hg).';
    }

    const chol = Number(form.chol);
    if (!form.chol.trim() || !Number.isFinite(chol) || chol <= 0) {
      errors.chol = 'Cholestérol requis (> 0 mg/dL).';
    }

    const thalach = Number(form.thalach);
    if (!form.thalach.trim() || !Number.isFinite(thalach) || thalach <= 0) {
      errors.thalach = 'Fréquence cardiaque max requise (> 0 bpm).';
    }

    const oldpeak = Number(form.oldpeak);
    if (form.oldpeak.trim() === '' || !Number.isFinite(oldpeak) || oldpeak < 0) {
      errors.oldpeak = 'Dépression ST requise (≥ 0).';
    }

    setFieldErrors(errors);
    if (Object.keys(errors).length > 0) return null;

    return {
      age,
      sex: Number(form.sex) as 0 | 1,
      cp: Number(form.cp) as 1 | 2 | 3 | 4,
      trestbps,
      chol,
      fbs: Number(form.fbs) as 0 | 1,
      restecg: Number(form.restecg) as 0 | 1 | 2,
      thalach,
      exang: Number(form.exang) as 0 | 1,
      oldpeak,
      slope: Number(form.slope) as 1 | 2 | 3,
      ca: Number(form.ca) as 0 | 1 | 2 | 3,
      thal: Number(form.thal) as 3 | 6 | 7,
    };
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setApiError(null);
    const payload = validateAndBuildPayload();
    if (!payload) return;

    setIsSubmitting(true);
    try {
      const response = await cardioApi.predictMl(payload);
      setResult(response);
    } catch (err) {
      setApiError(
        err instanceof ApiError
          ? err
          : new ApiError('Erreur lors de la prédiction ML.', 'server')
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleLoadExample = () => {
    setForm(toFormValues(FICTIVE_ML_EXAMPLE));
    setFieldErrors({});
    setApiError(null);
  };

  const handleReset = () => {
    setForm(EMPTY_FORM);
    setFieldErrors({});
    setResult(null);
    setApiError(null);
  };

  const probPct = result ? Math.round(result.probability * 10000) / 100 : 0;
  const thresholdPct = result ? Math.round(result.threshold * 10000) / 100 : 45;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="font-display text-2xl font-bold text-[#0F172A] sm:text-3xl">
            Analyse cardiovasculaire (Machine Learning)
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Simulation expérimentale sur les 13 variables du dataset académique UCI Heart Disease (Cleveland).
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={handleLoadExample}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#2563EB]/30 bg-[#2563EB]/5 px-3.5 py-2 text-xs font-semibold text-[#2563EB] transition hover:bg-[#2563EB]/10"
          >
            <Sparkles className="h-4 w-4" aria-hidden="true" />
            Charger l’exemple fictif
          </button>
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50"
          >
            <RotateCcw className="h-4 w-4" aria-hidden="true" />
            Réinitialiser
          </button>
        </div>
      </div>

      <AcademicBanner />

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Form */}
        <form
          onSubmit={handleSubmit}
          noValidate
          className="space-y-6 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6 lg:col-span-7"
        >
          {/* Section 1 */}
          <fieldset className="space-y-4">
            <legend className="font-display text-base font-bold text-[#0F172A]">
              1. Profil & symptômes
            </legend>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label htmlFor="ml-age" className="block text-xs font-semibold text-slate-700">
                  Âge (années) <span className="font-mono text-slate-400">age</span>
                </label>
                <input
                  id="ml-age"
                  type="number"
                  step="1"
                  min="1"
                  max="120"
                  value={form.age}
                  onChange={(e) => updateField('age', e.target.value)}
                  placeholder="Ex. 48"
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                />
                {fieldErrors.age && <p className="mt-1 text-xs text-[#DC2626]">{fieldErrors.age}</p>}
              </div>

              <div>
                <label htmlFor="ml-sex" className="block text-xs font-semibold text-slate-700">
                  Sexe biologique <span className="font-mono text-slate-400">sex</span>
                </label>
                <select
                  id="ml-sex"
                  value={form.sex}
                  onChange={(e) => updateField('sex', e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                >
                  <option value="1">1 — Homme</option>
                  <option value="0">0 — Femme</option>
                </select>
              </div>

              <div>
                <label htmlFor="ml-cp" className="block text-xs font-semibold text-slate-700">
                  Type de douleur thoracique <span className="font-mono text-slate-400">cp</span>
                </label>
                <select
                  id="ml-cp"
                  value={form.cp}
                  onChange={(e) => updateField('cp', e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                >
                  <option value="1">1 — Angor typique</option>
                  <option value="2">2 — Angor atypique</option>
                  <option value="3">3 — Douleur non angineuse</option>
                  <option value="4">4 — Asymptomatique</option>
                </select>
              </div>

              <div>
                <label htmlFor="ml-exang" className="block text-xs font-semibold text-slate-700">
                  Angor induit par l’effort <span className="font-mono text-slate-400">exang</span>
                </label>
                <select
                  id="ml-exang"
                  value={form.exang}
                  onChange={(e) => updateField('exang', e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                >
                  <option value="0">0 — Non</option>
                  <option value="1">1 — Oui</option>
                </select>
              </div>
            </div>
          </fieldset>

          {/* Section 2 */}
          <fieldset className="space-y-4 border-t border-slate-100 pt-5">
            <legend className="font-display text-base font-bold text-[#0F172A]">
              2. Paramètres cliniques & biologiques
            </legend>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label htmlFor="ml-trestbps" className="block text-xs font-semibold text-slate-700">
                  Pression artérielle au repos (mm Hg) <span className="font-mono text-slate-400">trestbps</span>
                </label>
                <input
                  id="ml-trestbps"
                  type="number"
                  step="any"
                  min="1"
                  value={form.trestbps}
                  onChange={(e) => updateField('trestbps', e.target.value)}
                  placeholder="Ex. 124"
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                />
                {fieldErrors.trestbps && <p className="mt-1 text-xs text-[#DC2626]">{fieldErrors.trestbps}</p>}
              </div>

              <div>
                <label htmlFor="ml-chol" className="block text-xs font-semibold text-slate-700">
                  Cholestérol sérique (mg/dL) <span className="font-mono text-slate-400">chol</span>
                </label>
                <input
                  id="ml-chol"
                  type="number"
                  step="any"
                  min="1"
                  value={form.chol}
                  onChange={(e) => updateField('chol', e.target.value)}
                  placeholder="Ex. 274"
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                />
                {fieldErrors.chol && <p className="mt-1 text-xs text-[#DC2626]">{fieldErrors.chol}</p>}
              </div>

              <div>
                <label htmlFor="ml-fbs" className="block text-xs font-semibold text-slate-700">
                  Glycémie à jeun &gt; 120 mg/dL <span className="font-mono text-slate-400">fbs</span>
                </label>
                <select
                  id="ml-fbs"
                  value={form.fbs}
                  onChange={(e) => updateField('fbs', e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                >
                  <option value="0">0 — Non (≤ 120 mg/dL)</option>
                  <option value="1">1 — Oui (&gt; 120 mg/dL)</option>
                </select>
              </div>

              <div>
                <label htmlFor="ml-thalach" className="block text-xs font-semibold text-slate-700">
                  Fréquence cardiaque max atteinte (bpm) <span className="font-mono text-slate-400">thalach</span>
                </label>
                <input
                  id="ml-thalach"
                  type="number"
                  step="any"
                  min="1"
                  value={form.thalach}
                  onChange={(e) => updateField('thalach', e.target.value)}
                  placeholder="Ex. 166"
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                />
                {fieldErrors.thalach && <p className="mt-1 text-xs text-[#DC2626]">{fieldErrors.thalach}</p>}
              </div>
            </div>
          </fieldset>

          {/* Section 3 */}
          <fieldset className="space-y-4 border-t border-slate-100 pt-5">
            <legend className="font-display text-base font-bold text-[#0F172A]">
              3. Électrocardiogramme & examens complémentaires
            </legend>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label htmlFor="ml-restecg" className="block text-xs font-semibold text-slate-700">
                  ECG au repos <span className="font-mono text-slate-400">restecg</span>
                </label>
                <select
                  id="ml-restecg"
                  value={form.restecg}
                  onChange={(e) => updateField('restecg', e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                >
                  <option value="0">0 — Normal</option>
                  <option value="1">1 — Anomalie de l’onde ST-T</option>
                  <option value="2">2 — Hypertrophie ventriculaire gauche</option>
                </select>
              </div>

              <div>
                <label htmlFor="ml-oldpeak" className="block text-xs font-semibold text-slate-700">
                  Dépression ST (effort vs repos) <span className="font-mono text-slate-400">oldpeak</span>
                </label>
                <input
                  id="ml-oldpeak"
                  type="number"
                  step="0.1"
                  min="0"
                  value={form.oldpeak}
                  onChange={(e) => updateField('oldpeak', e.target.value)}
                  placeholder="Ex. 0.5"
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                />
                {fieldErrors.oldpeak && <p className="mt-1 text-xs text-[#DC2626]">{fieldErrors.oldpeak}</p>}
              </div>

              <div>
                <label htmlFor="ml-slope" className="block text-xs font-semibold text-slate-700">
                  Pente du segment ST à l’effort <span className="font-mono text-slate-400">slope</span>
                </label>
                <select
                  id="ml-slope"
                  value={form.slope}
                  onChange={(e) => updateField('slope', e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                >
                  <option value="1">1 — Ascendante (upsloping)</option>
                  <option value="2">2 — Plate (flat)</option>
                  <option value="3">3 — Descendante (downsloping)</option>
                </select>
              </div>

              <div>
                <label htmlFor="ml-ca" className="block text-xs font-semibold text-slate-700">
                  Vaisseaux colorés par fluoroscopie <span className="font-mono text-slate-400">ca</span>
                </label>
                <select
                  id="ml-ca"
                  value={form.ca}
                  onChange={(e) => updateField('ca', e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                >
                  <option value="0">0 vaisseau</option>
                  <option value="1">1 vaisseau</option>
                  <option value="2">2 vaisseaux</option>
                  <option value="3">3 vaisseaux</option>
                </select>
              </div>

              <div className="sm:col-span-2">
                <label htmlFor="ml-thal" className="block text-xs font-semibold text-slate-700">
                  Résultat scintigraphie au thallium <span className="font-mono text-slate-400">thal</span>
                </label>
                <select
                  id="ml-thal"
                  value={form.thal}
                  onChange={(e) => updateField('thal', e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/20"
                >
                  <option value="3">3 — Normal</option>
                  <option value="6">6 — Défaut fixe</option>
                  <option value="7">7 — Défaut réversible</option>
                </select>
              </div>
            </div>
          </fieldset>

          <div className="flex items-center justify-end gap-3 border-t border-slate-100 pt-4">
            <button
              type="submit"
              disabled={isSubmitting}
              className="inline-flex items-center gap-2 rounded-xl bg-[#2563EB] px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Activity className="h-4 w-4" aria-hidden="true" />
              {isSubmitting ? 'Calcul en cours…' : 'Lancer la classification expérimentale'}
            </button>
          </div>
        </form>

        {/* Result Panel */}
        <div className="space-y-4 lg:col-span-5">
          {apiError && <ErrorAlert error={apiError} />}

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
            <div className="mb-4 flex items-center gap-2">
              <FlaskConical className="h-5 w-5 text-[#2563EB]" aria-hidden="true" />
              <h2 className="font-display text-lg font-bold text-[#0F172A]">
                Résultat expérimental du modèle
              </h2>
            </div>

            {!result ? (
              <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/60 p-6 text-center text-xs text-slate-500">
                <p>
                  Renseignez les 13 variables (ou cliquez sur <span className="font-semibold">Charger l’exemple fictif</span>)
                  puis soumettez le formulaire pour interroger <code className="font-mono">POST /ml/predict</code>.
                </p>
              </div>
            ) : (
              <div className="space-y-5" aria-live="polite">
                {/* Classification badge */}
                <div
                  className={`rounded-2xl border p-4 ${
                    result.prediction === 1
                      ? 'border-amber-300 bg-amber-50/80'
                      : 'border-[#0D9488]/30 bg-teal-50/70'
                  }`}
                >
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                    Classification expérimentale
                  </p>
                  <p className="mt-1 font-display text-xl font-bold text-[#0F172A]">
                    {result.prediction === 1
                      ? 'Classe positive (1) — Score supérieur au seuil'
                      : 'Classe négative (0) — Score inférieur au seuil'}
                  </p>
                  <p className="mt-1 text-xs text-slate-700">
                    Modèle : <span className="font-mono font-semibold">{result.model_name}</span>
                  </p>
                </div>

                {/* Probability Gauge vs Threshold */}
                <div className="space-y-2">
                  <div className="flex items-end justify-between">
                    <div>
                      <p className="text-xs font-medium text-slate-500">Score de probabilité du modèle</p>
                      <p className="font-mono text-3xl font-bold text-[#0F172A]">{probPct.toFixed(2)} %</p>
                    </div>
                    <div className="text-right">
                      <p className="text-xs font-medium text-slate-500">Seuil de décision</p>
                      <p className="font-mono text-lg font-semibold text-[#2563EB]">
                        {thresholdPct.toFixed(0)} % ({result.threshold.toFixed(2)})
                      </p>
                    </div>
                  </div>

                  <div className="relative h-4 w-full overflow-hidden rounded-full bg-slate-100">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        result.prediction === 1 ? 'bg-amber-500' : 'bg-[#0D9488]'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, probPct))}%` }}
                    />
                    <div
                      className="absolute top-0 bottom-0 w-0.5 bg-[#0F172A]"
                      style={{ left: `${thresholdPct}%` }}
                      title={`Seuil ${result.threshold}`}
                    />
                  </div>
                  <div className="flex justify-between font-mono text-[10px] text-slate-400">
                    <span>0.00</span>
                    <span>Seuil ({result.threshold.toFixed(2)})</span>
                    <span>1.00</span>
                  </div>
                </div>

                {/* Important non-clinical interpretation note */}
                <div className="flex items-start gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700">
                  <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#2563EB]" aria-hidden="true" />
                  <p>
                    Cette valeur ({result.probability.toFixed(4)}) est un score mathématique issu d’un modèle entraîné
                    sur 242 observations UCI Cleveland. Elle ne représente pas une probabilité clinique validée.
                  </p>
                </div>

                {/* Backend disclaimer */}
                <div className="flex items-start gap-2 rounded-xl border border-[#DC2626]/25 bg-red-50/80 p-3 text-xs text-red-950">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#DC2626]" aria-hidden="true" />
                  <p className="font-medium">{result.disclaimer}</p>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
