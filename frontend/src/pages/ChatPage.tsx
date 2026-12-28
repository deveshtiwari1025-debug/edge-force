import { useState, useEffect } from "react";

interface PerformanceMetrics {
  load_time_s: number;
  total_tokens: number;
  generation_time_s: number;
  tokens_per_second: number;
  peak_ram_mb: number;
  peak_vram_mb: number;
}

interface ModelStatus {
  running: boolean;
  model: string | null;
  metrics: PerformanceMetrics | null;
  crash_detected: boolean;
}

const ChatPage = () => {
  const [messages, setMessages] = useState<{ role: "user" | "assistant"; content: string }[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState<ModelStatus>({
    running: false,
    model: null,
    metrics: null,
    crash_detected: false,
  });
  const [lastMetrics, setLastMetrics] = useState<PerformanceMetrics | null>(null);

  // Poll model status on mount
  useEffect(() => {
    const checkStatus = async () => {
      if (window.pywebview?.api?.get_status) {
        try {
          const s = await window.pywebview.api.get_status();
          setStatus(s);
        } catch (e) {
          // Ignore errors on status check
        }
      }
    };
    checkStatus();
  }, []);

  const sendMessage = async () => {
    if (!input.trim()) return;
    const userMsg = { role: "user" as const, content: input };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      if (window.pywebview?.api?.chat) {
        const result = await window.pywebview.api.chat(input);
        setMessages((prev) => [
          ...prev,
          { role: "assistant", content: result.response },
        ]);
        if (result.metrics) {
          setLastMetrics(result.metrics);
        }
        // Refresh status after chat
        if (window.pywebview?.api?.get_status) {
          try {
            const s = await window.pywebview.api.get_status();
            setStatus(s);
          } catch (e) {
            // Ignore
          }
        }
      } else {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: "llama.cpp runner not available. Start a model first.",
          },
        ]);
      }
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: "Error: " + String(e) },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex flex-col h-full bg-white border-l border-gray-200">
      <div className="p-4 border-b border-gray-200">
        <h2 className="text-xl font-bold text-gray-800">Chat</h2>
        <p className="text-xs text-gray-500 mt-1">
          Talk to a running model. Start a model from the Catalog page first.
        </p>
        {!status.running && (
          <div className="mt-2 p-3 bg-amber-50 border border-amber-200 rounded text-amber-800 text-sm">
            No model running. Go to Catalog to download and start a model.
          </div>
        )}
        {status.crash_detected && (
          <div className="mt-2 p-3 bg-red-50 border border-red-200 rounded text-red-800 text-sm">
            Model crashed. Please restart it.
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 && (
          <div className="text-gray-400 text-sm italic">
            No messages yet. Send a message to start chatting.
          </div>
        )}
        {messages.map((m, i) => (
          <div
            key={i}
            className={`max-w-[80%] p-3 rounded ${
              m.role === "user"
                ? "ml-auto bg-blue-600 text-white"
                : "mr-auto bg-gray-100 text-gray-800"
            }`}
          >
            {m.content}
          </div>
        ))}
        {loading && (
          <div className="text-gray-500 text-sm italic">Assistant is typing...</div>
        )}
      </div>

      {/* Performance Dashboard (M5) */}
      {lastMetrics && (
        <div className="p-4 border-t border-gray-200 bg-gray-50">
          <h3 className="text-sm font-semibold text-gray-800 mb-3">
            Performance (last turn)
          </h3>
          <div className="grid grid-cols-2 gap-3">
            <div className="p-3 bg-white rounded border border-gray-200">
              <p className="text-xs text-gray-500 uppercase">Tokens/sec</p>
              <p className="text-lg font-mono text-gray-800">
                {lastMetrics.tokens_per_second.toFixed(1)}
              </p>
            </div>
            <div className="p-3 bg-white rounded border border-gray-200">
              <p className="text-xs text-gray-500 uppercase">Load time</p>
              <p className="text-lg font-mono text-gray-800">
                {lastMetrics.load_time_s.toFixed(2)} s
              </p>
            </div>
            <div className="p-3 bg-white rounded border border-gray-200">
              <p className="text-xs text-gray-500 uppercase">Total tokens</p>
              <p className="text-lg font-mono text-gray-800">
                {lastMetrics.total_tokens}
              </p>
            </div>
            <div className="p-3 bg-white rounded border border-gray-200">
              <p className="text-xs text-gray-500 uppercase">Generation time</p>
              <p className="text-lg font-mono text-gray-800">
                {lastMetrics.generation_time_s.toFixed(2)} s
              </p>
            </div>
            <div className="p-3 bg-white rounded border border-gray-200">
              <p className="text-xs text-gray-500 uppercase">Peak RAM</p>
              <p className="text-lg font-mono text-gray-800">
                {lastMetrics.peak_ram_mb.toFixed(0)} MB
              </p>
            </div>
            <div className="p-3 bg-white rounded border border-gray-200">
              <p className="text-xs text-gray-500 uppercase">Peak VRAM</p>
              <p className="text-lg font-mono text-gray-800">
                {lastMetrics.peak_vram_mb.toFixed(0)} MB
              </p>
            </div>
          </div>
        </div>
      )}

      {!lastMetrics && status.running && (
        <div className="p-4 border-t border-gray-200 bg-gray-50">
          <p className="text-xs text-gray-500">
            Send a message to see real performance metrics (tokens/sec, RAM, VRAM, load time).
          </p>
        </div>
      )}

      <div className="p-4 border-t border-gray-200">
        <div className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyPress={(e) => e.key === "Enter" && sendMessage()}
            placeholder="Type a message..."
            className="flex-1 px-4 py-2 border border-gray-300 rounded focus:ring-2 focus:ring-blue-500 outline-none disabled:opacity-50"
            disabled={loading || !status.running}
          />
          <button
            onClick={sendMessage}
            disabled={loading || !input.trim() || !status.running}
            className="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700 disabled:opacity-50"
          >
            Send
          </button>
        </div>
        {!status.running && (
          <p className="text-xs text-gray-500 mt-2">
            Start a model from the Catalog page to enable chat.
          </p>
        )}
      </div>
    </div>
  );
};

export default ChatPage;
