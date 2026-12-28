import type { HardwareSpec, ModelVerdict } from "../App";

interface CatalogPageProps {
  hardware: HardwareSpec | null;
  verdicts: ModelVerdict[];
  setVerdicts: (verdicts: ModelVerdict[]) => void;
}

const CatalogPage: React.FC<CatalogPageProps> = ({ hardware, verdicts, setVerdicts }) => {
  const loadVerdicts = async () => {
    if (!hardware) return;
    if (window.pywebview?.api?.estimate_fit) {
      const data = await window.pywebview.api.estimate_fit(hardware);
      setVerdicts(data);
    }
  };

  const verdictColor = (verdict: string) => {
    if (verdict.includes("full GPU offload")) return "bg-green-100 text-green-800";
    if (verdict.includes("partial GPU offload")) return "bg-yellow-100 text-yellow-800";
    if (verdict.includes("CPU only")) return "bg-orange-100 text-orange-800";
    return "bg-red-100 text-red-800";
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-gray-800">Model Catalog</h2>
        <p className="text-gray-600">
          Curated models with fit estimates for this machine.
        </p>
      </div>

      <button
        onClick={loadVerdicts}
        className="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700"
        disabled={!hardware || verdicts.length > 0}
      >
        {!hardware ? "Detect hardware first" : verdicts.length > 0 ? "Verdicts loaded" : "Load Fit Verdicts"}
      </button>

      {verdicts.length > 0 && (
        <div className="bg-white p-6 rounded border border-gray-200 overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-gray-200 text-gray-500 text-xs uppercase">
                <th className="pb-3">Model</th>
                <th className="pb-3">Size</th>
                <th className="pb-3">Quantization</th>
                <th className="pb-3">Context</th>
                <th className="pb-3">Needed VRAM</th>
                <th className="pb-3">Usable VRAM</th>
                <th className="pb-3">Est. -ngl</th>
                <th className="pb-3">Verdict</th>
              </tr>
            </thead>
            <tbody>
              {verdicts.map((v) => (
                <tr key={v.model_id} className="border-b border-gray-100">
                  <td className="py-3">{v.name}</td>
                  <td className="py-3">{v.size_gb} GB</td>
                  <td className="py-3">{v.quantizations.join(", ")}</td>
                  <td className="py-3">{v.context_size}</td>
                  <td className="py-3">{v.needed_vram_gb.toFixed(2)} GB</td>
                  <td className="py-3">{v.usable_vram_gb.toFixed(1)} GB</td>
                  <td className="py-3">{v.estimated_ngl}</td>
                  <td className="py-3">
                    <span className={`px-2 py-1 rounded text-xs font-medium ${verdictColor(v.verdict)}`}>
                      {v.verdict}
                    </span>
                    {v.estimate && (
                      <span className="text-[10px] text-gray-400 ml-1">(estimate)</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {!hardware && (
        <div className="p-4 bg-amber-50 border border-amber-200 rounded text-amber-800 text-sm">
          Please detect hardware first to see fit estimates.
        </div>
      )}
    </div>
  );
};

export default CatalogPage;
