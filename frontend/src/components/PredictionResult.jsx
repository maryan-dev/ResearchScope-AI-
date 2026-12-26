import { CATEGORY_NAMES, pct } from "../utils/labels";
import ConfidenceTarget from "./ConfidenceTarget";

export default function PredictionResult({ result, loading, error }) {
  return (
    <section className="card h-full" aria-live="polite">
      <h2 className="mb-4 text-base font-semibold text-navy-900">Prediction</h2>

      {loading && (
        <div className="space-y-3" data-testid="result-loading">
          <div className="h-24 animate-pulse rounded-xl bg-navy-100" />
          <div className="h-4 w-2/3 animate-pulse rounded bg-navy-100" />
          <div className="h-4 w-1/2 animate-pulse rounded bg-navy-100" />
        </div>
      )}

      {!loading && error && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {!loading && !error && !result && (
        <div className="rounded-xl border border-dashed border-navy-200 bg-navy-50/60 px-4 py-8 text-center">
          <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-full bg-teal-50 text-teal-600">
            <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <circle cx="11" cy="11" r="7" />
              <path d="m20 20-3.5-3.5" strokeLinecap="round" />
            </svg>
          </div>
          <p className="text-sm text-navy-500">
            Enter a paper title and abstract, then select{" "}
            <span className="font-medium text-navy-800">Analyze Research Paper</span> to see its predicted research
            category.
          </p>
        </div>
      )}

      {!loading && !error && result && (
        <div className="space-y-5">
          {/* Dark card: the ring fills up with the confidence */}
          <div className="flex items-center gap-5 rounded-xl border border-line bg-night px-5 py-6 font-card">
            <ConfidenceTarget value={result.confidence ?? 0} active={result.confidence != null} />
            <div className="min-w-0">
              <p
                className="break-words font-display text-2xl font-bold leading-tight text-white"
                data-testid="predicted-category"
              >
                {CATEGORY_NAMES[result.category] || result.category}
              </p>
              <p className="mt-1.5 text-xs text-muted">arXiv: {result.category}</p>
              {result.confidence != null && (
                <>
                  <p className="mt-4 text-3xl font-bold leading-none text-gold">{pct(result.confidence)}</p>
                  <p className="mt-1.5 text-xs text-muted">confidence</p>
                </>
              )}
            </div>
          </div>

          {result.confidence != null ? (
            result.probabilities?.length > 1 && (
              <div>
                <h3 className="text-sm font-medium text-navy-800">Nearest categories</h3>
                <ul className="mt-1 space-y-1 text-sm text-navy-500" data-testid="nearest-categories">
                  {result.probabilities.slice(1, 3).map((p) => (
                    <li key={p.category} className="flex justify-between">
                      <span>{CATEGORY_NAMES[p.category] || p.category}</span>
                      <span>{pct(p.probability)}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )
          ) : (
            <p className="text-sm text-navy-500">
              Confidence is not shown: {result.model} does not produce calibrated probabilities.
            </p>
          )}

          {result.keywords?.length > 0 && (
            <div className="border-t border-navy-100 pt-4">
              <h3 className="text-sm font-medium text-navy-800">Extracted Keywords</h3>
              <p className="mb-2 text-xs text-navy-500">Key terms found in your title and abstract</p>
              <ul className="flex flex-wrap gap-1.5" data-testid="keywords">
                {result.keywords.map((kw) => (
                  <li
                    key={kw}
                    className="rounded-full border border-teal-200 bg-teal-50 px-2.5 py-0.5 text-xs font-medium text-teal-800"
                  >
                    {kw}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <dl className="grid grid-cols-2 gap-3 border-t border-navy-100 pt-4 text-sm">
            <div>
              <dt className="text-navy-500">Model</dt>
              <dd className="font-medium text-navy-900">{result.model}</dd>
            </div>
          </dl>
        </div>
      )}
    </section>
  );
}
