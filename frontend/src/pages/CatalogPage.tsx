import { useEffect, useState } from "react";
import type { HardwareSpec, ModelVerdict } from "../App";

interface CatalogPageProps {
  hardware: HardwareSpec | null;
  verdicts: ModelVerdict[];
  setVerdicts: (verdicts: ModelVerdict[]) => void;
}

const errorMessage = (e: unknown): string =>
  e instanceof Error ? e.message : String(e);

const CatalogPage: React.FC<CatalogPageProps> = ({ hardware, verdicts, setVerdicts }) => {
  const [runningModel, setRunningModel] = useState<{
    id: string | null;
    path: string | null;
  } | null>(null);
  const [busy, setBusy] = useState<{
    kind: "start" | "stop";
    modelId: string | null;
  } | null>(null);
  const [rowErrors, setRowErrors] = useState<Record<string, string>>({});
  const [globalError, setGlobalError] = useState<string | null>(null);

  const refreshStatus = async () => {
    const api = window.pywebview?.api;
    if (!api?.get_status) return;
    try {
      const s = await api.get_status();
      if (s.running) {
        setRunningModel({ id: s.model_id ?? null, path: s.model ?? null });
      } else {
        setRunningModel(null);
      }
      if (s.error) setGlobalError(s.error);
    } catch {
      // Status check is best-effort; Start/Stop surface their own errors.
    }
  };

  useEffect(() => {
    void refreshStatus();
  }, []);

  const loadVerdicts = async () => {
    if (!hardware) return;
    if (window.pywebview?.api?.estimate_fit) {
      const data = await window.pywebview.api.estimate_fit(hardware);
      setVerdicts(data);
    }
  };

  const clearRowError = (id: string) => {
    setRowErrors((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
  };

  const handleStart = async (v: ModelVerdict) => {
    setGlobalError(null);
    clearRowError(v.model_id);
    const api = window.pywebview?.api;
    if (!api?.start_model) {
      setRowErrors((prev) => ({
        ...prev,
        [v.model_id]: "Desktop backend is unavailable. Launch EdgeForge with the desktop app.",
      }));
      return;
    }
    setBusy({ kind: "start", modelId: v.model_id });
    try {
      const threads = hardware?.cpu.logical_cores || 8;
      const res = await api.start_model(
        v.model_id,
        v.estimated_ngl,
        v.context_size,
        threads,
      );
      if (!res || !res.success) {
        setRowErrors((prev) => ({
          ...prev,
          [v.model_id]: res?.error || "Failed to start model.",
        }));
        return;
      }
      setRunningModel({ id: res.model_id ?? v.model_id, path: res.model ?? null });
    } catch (e) {
      setRowErrors((prev) => ({ ...prev, [v.model_id]: errorMessage(e) }));
    } finally {
      setBusy(null);
    }
  };

  const handleStop = async (rowId: string | null) => {
    setGlobalError(null);
    if (rowId) clearRowError(rowId);
    const api = window.pywebview?.api;
    if (!api?.stop_model) {
      setGlobalError("Desktop backend is unavailable. Launch EdgeForge with the desktop app.");
      return;
    }
    setBusy({ kind: "stop", modelId: rowId });
    try {
      const res = await api.stop_model();
      if (!res || !res.success) {
        const msg = res?.error || res?.message || "Failed to stop model.";
        if (rowId) setRowErrors((prev) => ({ ...prev, [rowId]: msg }));
        else setGlobalError(msg);
        return;
      }
      setRunningModel(null);
    } catch (e) {
      const msg = errorMessage(e);
      if (rowId) setRowErrors((prev) => ({ ...prev, [rowId]: msg }));
      else setGlobalError(msg);
    } finally {
      setBusy(null);
    }
  };

  const activeRowId =
    runningModel?.id && verdicts.some((v) => v.model_id === runningModel.id)
      ? runningModel.id
      : null;
  const anyRunning = runningModel !== null;
  const lockAll = busy !== null || anyRunning;

  const verdictColor = (verdict: string) => {
    if (verdict === "Runs well") return "bg-green-100 text-green-800";
    if (verdict === "Runs with offload, slower") return "bg-yellow-100 text-yellow-800";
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

      {anyRunning && !activeRowId && (
        <div className="p-4 bg-amber-50 border border-amber-200 rounded text-amber-800 text-sm flex items-center justify-between gap-4">
          <span>
            A model is running{runningModel?.path ? ` (${runningModel.path})` : ""},
            but it is not in this catalog list.
          </span>
          <button
            onClick={() => handleStop(null)}
            disabled={busy !== null}
            className="px-3 py-1 bg-red-600 text-white rounded hover:bg-red-700 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {busy?.kind === "stop" && busy.modelId === null ? "Stopping..." : "Stop running model"}
          </button>
        </div>
      )}

      {globalError && (
        <div className="p-4 bg-red-50 border border-red-200 rounded text-red-800 text-sm break-words">
          {globalError}
        </div>
      )}

      {verdicts.length > 0 && (
        <div className="bg-white p-6 rounded border border-gray-200 overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-gray-200 text-gray-500 text-xs uppercase">
                <th className="pb-3">Model</th>
                <th className="pb-3">Quant</th>
                <th className="pb-3">Context</th>
                <th className="pb-3">Weights</th>
                <th className="pb-3">KV cache</th>
                <th className="pb-3">Overhead</th>
                <th className="pb-3">Total</th>
                <th className="pb-3">Layers (GPU / RAM)</th>
                <th className="pb-3">Verdict</th>
                <th className="pb-3">Action</th>
              </tr>
            </thead>
            <tbody>
              {verdicts.map((v) => {
                const isRunningRow = activeRowId === v.model_id;
                const isBusyRow = busy?.modelId === v.model_id;
                const unsupported = v.verdict === "Won't fit";
                const error = rowErrors[v.model_id];

                return (
                  <tr
                    key={v.model_id}
                    className={`border-b border-gray-100 ${isRunningRow ? "bg-green-50" : ""}`}
                  >
                    <td className="py-3">{v.name}</td>
                    <td className="py-3">{v.quantization}</td>
                    <td className="py-3">{v.context_size}</td>
                    <td className="py-3">{v.memory.weights_gb.toFixed(2)} GB</td>
                    <td className="py-3">{v.memory.kv_cache_gb.toFixed(2)} GB</td>
                    <td className="py-3">{v.memory.runtime_overhead_gb.toFixed(2)} GB</td>
                    <td className="py-3">{v.memory.total_gb.toFixed(2)} GB</td>
                    <td className="py-3">{v.gpu_layers} / {v.ram_layers}</td>
                    <td className="py-3" title={v.detail}>
                      <span className={`px-2 py-1 rounded text-xs font-medium ${verdictColor(v.verdict)}`}>
                        {v.verdict}
                      </span>
                      {v.estimate && (
                        <span className="text-[10px] text-gray-400 ml-1">(estimate)</span>
                      )}
                      {v.suggestions.length > 0 && (
                        <p className="mt-1 text-[11px] text-gray-500 max-w-xs">
                          {v.suggestions[0]}
                        </p>
                      )}
                    </td>
                    <td className="py-3 align-top">
                      {isRunningRow ? (
                        <button
                          onClick={() => handleStop(v.model_id)}
                          disabled={busy !== null}
                          className="px-3 py-1 bg-red-600 text-white rounded text-sm hover:bg-red-700 disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          {isBusyRow && busy?.kind === "stop" ? "Stopping..." : "Stop"}
                        </button>
                      ) : (
                        <div className="flex flex-col items-start gap-1">
                          <button
                            onClick={() => handleStart(v)}
                            disabled={lockAll || unsupported}
                            title={
                              unsupported
                                ? "This model does not fit in this machine's RAM/VRAM."
                                : anyRunning
                                  ? "Stop the running model before starting another."
                                  : busy !== null
                                    ? "Another model is busy. Wait for it to finish."
                                    : undefined
                            }
                            className="px-3 py-1 bg-green-600 text-white rounded text-sm hover:bg-green-700 disabled:opacity-50 disabled:cursor-not-allowed"
                          >
                            {isBusyRow && busy?.kind === "start" ? "Starting..." : "Start"}
                          </button>
                          {isBusyRow && busy?.kind === "start" && (
                            <span className="text-[11px] text-gray-500">
                              Downloading if needed, then loading...
                            </span>
                          )}
                        </div>
                      )}
                      {error && (
                        <p className="mt-1 text-xs text-red-700 max-w-xs break-words">
                          {error}
                        </p>
                      )}
                    </td>
                  </tr>
                );
              })}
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
