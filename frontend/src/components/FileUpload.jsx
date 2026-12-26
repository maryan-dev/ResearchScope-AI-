import { useRef, useState } from "react";
import { extractFromFile } from "../services/api";

const ACCEPT = [".pdf", ".txt", ".md"];
const MAX_MB = 10;

export default function FileUpload({ onExtracted, disabled }) {
  const inputRef = useRef(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [status, setStatus] = useState(null); // { type: "ok" | "warn" | "error", text }

  const handle = async (file) => {
    if (!file) return;
    const ext = `.${file.name.split(".").pop().toLowerCase()}`;
    if (!ACCEPT.includes(ext)) {
      setStatus({ type: "error", text: "Unsupported file type. Upload a PDF, TXT or MD file." });
      return;
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      setStatus({ type: "error", text: `File is too large (max ${MAX_MB} MB).` });
      return;
    }
    setBusy(true);
    setStatus(null);
    try {
      const data = await extractFromFile(file);
      onExtracted(data);
      setStatus(
        data.abstract_heading_found && data.title
          ? { type: "ok", text: `Filled from ${data.filename}. Check the fields, then analyze.` }
          : {
              type: "warn",
              text: `Filled from ${data.filename}, but no ${data.title ? "“Abstract” heading" : "clear title"} was found. Please check and edit the fields.`,
            },
      );
    } catch (e) {
      setStatus({ type: "error", text: e.message });
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    if (!disabled && !busy) handle(e.dataTransfer.files?.[0]);
  };

  const statusColor = {
    ok: "text-teal-700",
    warn: "text-amber-700",
    error: "text-red-600",
  };

  return (
    <div>
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`flex flex-col items-center gap-3 rounded-xl border border-dashed px-4 py-4 text-center sm:flex-row sm:text-left ${
          dragging ? "border-teal-500 bg-teal-50" : "border-navy-200 bg-navy-50/60"
        }`}
        data-testid="dropzone"
      >
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-white text-teal-600 ring-1 ring-navy-100">
          <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <path d="M12 16V4m0 0-4 4m4-4 4 4M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </div>
        <div className="flex-1">
          <p className="text-sm font-medium text-navy-800">Upload a paper to fill the fields</p>
          <p className="text-xs text-navy-500">PDF, TXT or MD · up to {MAX_MB} MB · or drag and drop here</p>
        </div>
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={disabled || busy}
          className="inline-flex items-center gap-2 rounded-lg border border-teal-600 bg-white px-4 py-2 text-sm font-medium text-teal-700 hover:bg-teal-50 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {busy && (
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-teal-200 border-t-teal-600" aria-hidden="true" />
          )}
          {busy ? "Reading…" : "Choose file"}
        </button>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT.join(",")}
          className="hidden"
          onChange={(e) => handle(e.target.files?.[0])}
          data-testid="file-input"
          aria-label="Upload paper file"
        />
      </div>
      {status && (
        <p className={`mt-1.5 text-sm ${statusColor[status.type]}`} role={status.type === "error" ? "alert" : "status"}>
          {status.text}
        </p>
      )}
    </div>
  );
}
