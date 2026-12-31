import HardwarePage from "./pages/HardwarePage";
import CatalogPage from "./pages/CatalogPage";
import ChatPage from "./pages/ChatPage";
import { useState } from "react";

export type Page = "hardware" | "catalog" | "chat";

export interface HardwareSpec {
  os: { name: string; version: string; architecture: string };
  cpu: { name: string; physical_cores: number; logical_cores: number };
  ram: { total_gb: number; available_gb: number };
  gpu: {
    name: string;
    vram_total_mb: number;
    vram_usable_mb: number;
  } | null;
}

export interface ModelMemory {
  weights_gb: number;
  active_weights_gb: number;
  kv_cache_gb: number;
  runtime_overhead_gb: number;
  total_gb: number;
}

export interface ModelVerdict {
  model_id: string;
  name: string;
  quantization: string;
  quantizations: string[];
  size_gb: number;
  context_size: number;
  total_layers: number;
  gpu_layers: number;
  ram_layers: number;
  memory: ModelMemory;
  moe: boolean;
  total_parameters_b: number;
  active_parameters_b: number;
  usable_vram_gb: number;
  usable_ram_gb: number;
  vram_used_gb: number;
  ram_used_gb: number;
  unified_memory: boolean;
  verdict: string;
  mode: string;
  detail: string;
  suggestions: string[];
  estimated_ngl: number;
  needed_vram_gb: number;
  system_ram_gb: number;
  confidence: string;
  estimate: boolean;
}

interface AppProps {}

const App: React.FC<AppProps> = () => {
  const [page, setPage] = useState<Page>("hardware");
  const [hardware, setHardware] = useState<HardwareSpec | null>(null);
  const [verdicts, setVerdicts] = useState<ModelVerdict[]>([]);

  const navItem = (label: string, p: Page, active: boolean) => (
    <button
      onClick={() => setPage(p)}
      className={`w-full px-4 py-2 text-left rounded ${
        active
          ? "bg-blue-600 text-white"
          : "bg-gray-100 text-gray-700 hover:bg-gray-200"
      }`}
    >
      {label}
    </button>
  );

  return (
    <div className="flex h-screen bg-gray-50">
      {/* Sidebar */}
      <aside className="w-64 bg-white border-r border-gray-200 p-4">
        <h1 className="text-xl font-bold text-gray-800 mb-6">EdgeForge</h1>
        {navItem("Hardware", "hardware", page === "hardware")}
        {navItem("Catalog", "catalog", page === "catalog")}
        {navItem("Chat", "chat", page === "chat")}
      </aside>

      {/* Main content */}
      <main className="flex-1 overflow-auto p-8">
        {page === "hardware" && <HardwarePage hardware={hardware} setHardware={setHardware} />}
        {page === "catalog" && <CatalogPage hardware={hardware} verdicts={verdicts} setVerdicts={setVerdicts} />}
        {page === "chat" && <ChatPage />}
      </main>
    </div>
  );
};

export default App;
