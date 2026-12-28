interface ChatResult {
  response: string;
  metrics: {
    load_time_s: number;
    total_tokens: number;
    generation_time_s: number;
    tokens_per_second: number;
    peak_ram_mb: number;
    peak_vram_mb: number;
  } | null;
}

interface ModelStatus {
  running: boolean;
  model: string | null;
  metrics: ChatResult["metrics"] | null;
  crash_detected: boolean;
}

declare interface Window {
  pywebview?: {
    api: {
      detect_hardware: () => Promise<any>;
      estimate_fit: (hardware: any) => Promise<any[]>;
      chat: (message: string) => Promise<ChatResult>;
      start_model: (
        model_path: string,
        ngl: number,
        ctx?: number,
        threads?: number,
        port?: number,
      ) => Promise<any>;
      stop_model: () => Promise<any>;
      get_status: () => Promise<ModelStatus>;
    };
  };
}
