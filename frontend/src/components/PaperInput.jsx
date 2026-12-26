import { useState } from "react";
import FileUpload from "./FileUpload";

const TITLE_MIN = 3;
const ABSTRACT_MIN = 20;

function validate(title, abstract) {
  const errors = {};
  if (title.trim().length < TITLE_MIN) errors.title = `Enter a title (at least ${TITLE_MIN} characters).`;
  if (abstract.trim().length < ABSTRACT_MIN)
    errors.abstract = `Enter an abstract (at least ${ABSTRACT_MIN} characters).`;
  return errors;
}

export default function PaperInput({ onAnalyze, onClear, loading }) {
  const [title, setTitle] = useState("");
  const [abstract, setAbstract] = useState("");
  const [errors, setErrors] = useState({});
  const [uploadKey, setUploadKey] = useState(0); // remounts FileUpload to reset its message

  const fillFromFile = ({ title: t, abstract: a }) => {
    setTitle(t || "");
    setAbstract(a || "");
    setErrors({});
    onClear(); // an old prediction no longer matches the new text
  };

  const submit = (e) => {
    e.preventDefault();
    const found = validate(title, abstract);
    setErrors(found);
    if (Object.keys(found).length === 0) onAnalyze(title.trim(), abstract.trim());
  };

  const clear = () => {
    setTitle("");
    setAbstract("");
    setErrors({});
    setUploadKey((k) => k + 1);
    onClear();
  };

  return (
    <form onSubmit={submit} noValidate className="card space-y-4">
      <h2 className="text-base font-semibold text-navy-900">Paper details</h2>

      <FileUpload key={uploadKey} onExtracted={fillFromFile} disabled={loading} />

      <div className="flex items-center gap-3 text-xs uppercase tracking-wide text-navy-500/70" aria-hidden="true">
        <span className="h-px flex-1 bg-navy-100" />
        or type it in
        <span className="h-px flex-1 bg-navy-100" />
      </div>

      <div>
        <label htmlFor="title" className="label">Paper Title</label>
        <input
          id="title"
          type="text"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="e.g. Attention Is All You Need"
          className={`field ${errors.title ? "field-error" : ""}`}
          aria-invalid={!!errors.title}
          disabled={loading}
        />
        {errors.title && <p className="mt-1 text-sm text-red-600">{errors.title}</p>}
      </div>

      <div>
        <label htmlFor="abstract" className="label">Paper Abstract</label>
        <textarea
          id="abstract"
          rows={9}
          value={abstract}
          onChange={(e) => setAbstract(e.target.value)}
          placeholder="Paste the paper abstract here…"
          className={`field resize-y ${errors.abstract ? "field-error" : ""}`}
          aria-invalid={!!errors.abstract}
          disabled={loading}
        />
        <div className="mt-1 flex justify-between text-sm">
          <span className="text-red-600">{errors.abstract}</span>
          <span className="text-navy-500/70">{abstract.trim().split(/\s+/).filter(Boolean).length} words</span>
        </div>
      </div>

      <div className="flex flex-col gap-2 sm:flex-row">
        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-teal-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm shadow-teal-600/30 hover:bg-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-500/40 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {loading && (
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" aria-hidden="true" />
          )}
          {loading ? "Analyzing…" : "Analyze Research Paper"}
        </button>
        <button
          type="button"
          onClick={clear}
          disabled={loading}
          className="rounded-lg border border-navy-200 bg-white px-5 py-2.5 text-sm font-medium text-navy-800 hover:bg-navy-50 disabled:opacity-60"
        >
          Clear
        </button>
      </div>
    </form>
  );
}
