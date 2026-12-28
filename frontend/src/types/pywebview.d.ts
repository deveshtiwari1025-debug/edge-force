declare interface Window {
  pywebview?: {
    api: {
      detect_hardware: () => Promise<any>;
      estimate_fit: (hardware: any) => Promise<any[]>;
      chat: (message: string) => Promise<string>;
    };
  };
}
