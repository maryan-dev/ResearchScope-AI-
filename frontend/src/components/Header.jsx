export default function Header() {
  return (
    <header className="bg-night pb-28 sm:pb-32">
      <div className="mx-auto max-w-5xl px-4 sm:px-6">
        <div className="flex items-center gap-3 py-5">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500 shadow-lg shadow-teal-500/30">
            <svg viewBox="0 0 24 24" className="h-5 w-5 text-white" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <circle cx="12" cy="12" r="9" />
              <circle cx="12" cy="12" r="4.5" />
              <path d="M12 12 18.5 5.5" strokeLinecap="round" />
            </svg>
          </div>
          <div>
            <h1 className="text-lg font-semibold leading-tight text-white">ResearchScope AI</h1>
            <p className="text-sm text-navy-200">Intelligent Research Paper Analyzer</p>
          </div>
        </div>

        <div className="pt-6 sm:pt-10">
          <h2 className="max-w-2xl text-2xl font-semibold tracking-tight text-white sm:text-3xl">
            Classify a research paper from its <span className="text-teal-300">title and abstract</span>
          </h2>
          <p className="mt-2 max-w-xl text-sm text-navy-200 sm:text-base">
            Get its arXiv research category and the key terms found in the text.
          </p>
        </div>
      </div>
    </header>
  );
}
