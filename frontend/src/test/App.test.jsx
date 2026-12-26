import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

const json = (status, body) => Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });

function mockFetch(predict) {
  globalThis.fetch = vi.fn(() => predict());
}

async function fill(user) {
  await user.type(screen.getByLabelText("Paper Title"), "A study of galaxies");
  await user.type(screen.getByLabelText("Paper Abstract"), "We measure the star formation rate of distant galaxies.");
}

describe("App", () => {
  beforeEach(() => mockFetch(() => json(200, {})));
  afterEach(() => vi.restoreAllMocks());

  it("does not show the model performance table", () => {
    render(<App />);
    expect(screen.queryByText("Model Performance")).not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("validates empty input without calling the API", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Analyze Research Paper" }));
    expect(screen.getByText(/Enter a title/)).toBeInTheDocument();
    expect(screen.getByText(/Enter an abstract/)).toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("shows loading, then the prediction with confidence", async () => {
    let resolve;
    mockFetch(() => new Promise((r) => (resolve = r)));
    const user = userEvent.setup();
    render(<App />);
    await fill(user);
    await user.click(screen.getByRole("button", { name: "Analyze Research Paper" }));
    expect(screen.getByRole("button", { name: /Analyzing/ })).toBeDisabled();
    expect(screen.getByTestId("result-loading")).toBeInTheDocument();

    resolve({ ok: true, status: 200, json: () => Promise.resolve({
      category: "astro-ph", confidence: 0.92, model: "Logistic Regression",
      preprocessing_version: "letters_only", preprocessing_label: "Letters Only",
      probabilities: [{ category: "astro-ph", probability: 0.92 }, { category: "physics", probability: 0.05 }],
      keywords: ["star formation", "distant galaxies"],
    }) });
    expect(await screen.findByTestId("predicted-category")).toHaveTextContent("Astrophysics");
    const tags = screen.getByTestId("keywords");
    expect(tags.querySelectorAll("li")).toHaveLength(2);
    expect(tags).toHaveTextContent("star formation");
    expect(tags).not.toHaveTextContent("Astrophysics");
    expect(screen.getByText("92.0%")).toBeInTheDocument();
    expect(screen.getByTestId("nearest-categories")).toHaveTextContent("Physics5.0%");
    expect(screen.getByText("Logistic Regression")).toBeInTheDocument();
    expect(screen.queryByText("Letters Only")).not.toBeInTheDocument();
  });

  it("hides confidence when the model has no probabilities", async () => {
    mockFetch(() => json(200, { category: "math", confidence: null, probabilities: null,
      model: "Linear SVM", preprocessing_version: "raw_text", preprocessing_label: "Raw Text" }));
    const user = userEvent.setup();
    render(<App />);
    await fill(user);
    await user.click(screen.getByRole("button", { name: "Analyze Research Paper" }));
    expect(await screen.findByTestId("predicted-category")).toHaveTextContent("Mathematics");
    expect(screen.getByText(/Confidence is not shown/)).toBeInTheDocument();
  });

  it("shows API errors", async () => {
    mockFetch(() => json(422, { detail: [{ msg: "Value error, Abstract must contain words." }] }));
    const user = userEvent.setup();
    render(<App />);
    await fill(user);
    await user.click(screen.getByRole("button", { name: "Analyze Research Paper" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Abstract must contain words.");
  });

  it("clears inputs and result", async () => {
    mockFetch(() => json(200, { category: "cs", confidence: 0.5, probabilities: [{ category: "cs", probability: 0.5 }],
      model: "M", preprocessing_version: "raw_text", preprocessing_label: "Raw Text" }));
    const user = userEvent.setup();
    render(<App />);
    await fill(user);
    await user.click(screen.getByRole("button", { name: "Analyze Research Paper" }));
    await screen.findByTestId("predicted-category");
    await user.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.getByLabelText("Paper Title")).toHaveValue("");
    await waitFor(() => expect(screen.queryByTestId("predicted-category")).not.toBeInTheDocument());
  });

  it("fills the fields from an uploaded file", async () => {
    mockFetch(() => json(200, { filename: "paper.pdf", title: "Dwarf galaxies",
      abstract: "We measure star formation histories of dwarf galaxies.", abstract_heading_found: true }));
    const user = userEvent.setup();
    render(<App />);
    const file = new File(["%PDF-1.4"], "paper.pdf", { type: "application/pdf" });
    await user.upload(screen.getByTestId("file-input"), file);
    expect(await screen.findByText(/Filled from paper.pdf/)).toBeInTheDocument();
    expect(screen.getByLabelText("Paper Title")).toHaveValue("Dwarf galaxies");
    expect(screen.getByLabelText("Paper Abstract")).toHaveValue("We measure star formation histories of dwarf galaxies.");
    const [url, opts] = fetch.mock.calls[0];
    expect(url).toMatch(/\/extract$/);
    expect(opts.body).toBeInstanceOf(FormData);
  });

  it("warns when no abstract heading was found", async () => {
    mockFetch(() => json(200, { filename: "notes.txt", title: "Some title",
      abstract: "Opening text of the paper used as abstract.", abstract_heading_found: false }));
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByTestId("file-input"), new File(["x"], "notes.txt", { type: "text/plain" }));
    expect(await screen.findByText(/no .Abstract. heading was found/)).toBeInTheDocument();
  });

  it("rejects unsupported files without calling the API", async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);
    await user.upload(screen.getByTestId("file-input"), new File(["x"], "paper.docx"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Unsupported file type");
    expect(fetch).not.toHaveBeenCalled();
  });

  it("shows upload errors from the API", async () => {
    mockFetch(() => json(422, { detail: "No text found in the PDF. Scanned (image-only) PDFs are not supported." }));
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByTestId("file-input"), new File(["%PDF"], "scan.pdf", { type: "application/pdf" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Scanned");
  });
});
