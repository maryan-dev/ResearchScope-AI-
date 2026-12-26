import { useState } from "react";
import Header from "./components/Header";
import PaperInput from "./components/PaperInput";
import PredictionResult from "./components/PredictionResult";
import { predictPaper } from "./services/api";

export default function App() {
  const [result, setResult] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState("");

  const analyze = async (title, abstract) => {
    setPredicting(true);
    setPredictError("");
    setResult(null);
    try {
      setResult(await predictPaper(title, abstract));
    } catch (e) {
      setPredictError(e.message);
    } finally {
      setPredicting(false);
    }
  };

  const clear = () => {
    setResult(null);
    setPredictError("");
  };

  return (
    <div className="min-h-screen">
      <Header />
      <main className="mx-auto -mt-20 max-w-5xl px-4 pb-10 sm:-mt-24 sm:px-6">
        <div className="grid gap-6 lg:grid-cols-5">
          <div className="lg:col-span-3">
            <PaperInput onAnalyze={analyze} onClear={clear} loading={predicting} />
          </div>
          <div className="lg:col-span-2">
            <PredictionResult result={result} loading={predicting} error={predictError} />
          </div>
        </div>
      </main>
    </div>
  );
}
