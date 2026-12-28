import type { HardwareSpec } from "../App";

interface HardwarePageProps {
  hardware: HardwareSpec | null;
  setHardware: (spec: HardwareSpec) => void;
}

const HardwarePage: React.FC<HardwarePageProps> = ({ hardware, setHardware }) => {
  const loadHardware = async () => {
    if (window.pywebview?.api?.detect_hardware) {
      const data = await window.pywebview.api.detect_hardware();
      setHardware(data);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-gray-800">Hardware Detection</h2>
        <p className="text-gray-600">
          Detect CPU, RAM, GPU, VRAM, and OS of this machine.
        </p>
      </div>

      <button
        onClick={loadHardware}
        className="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700"
        disabled={!!hardware}
      >
        {hardware ? "Hardware already detected" : "Detect Hardware"}
      </button>

      {hardware && (
        <div className="bg-white p-6 rounded border border-gray-200 space-y-4">
          <h3 className="text-lg font-semibold text-gray-800">System Information</h3>
          <div className="grid grid-cols-2 gap-4">
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">OS Name</p>
              <p className="text-gray-800">{hardware.os.name}</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">OS Version</p>
              <p className="text-gray-800">{hardware.os.version}</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">Architecture</p>
              <p className="text-gray-800">{hardware.os.architecture}</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">CPU</p>
              <p className="text-gray-800">{hardware.cpu.name}</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">Physical Cores</p>
              <p className="text-gray-800">{hardware.cpu.physical_cores}</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">Logical Cores</p>
              <p className="text-gray-800">{hardware.cpu.logical_cores}</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">Total RAM</p>
              <p className="text-gray-800">{hardware.ram.total_gb.toFixed(2)} GB</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">Available RAM</p>
              <p className="text-gray-800">{hardware.ram.available_gb.toFixed(2)} GB</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">GPU</p>
              <p className="text-gray-800">{hardware.gpu ? hardware.gpu.name : "None detected"}</p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">VRAM Total</p>
              <p className="text-gray-800">
                {hardware.gpu ? hardware.gpu.vram_total_mb + " MB" : "—"}
              </p>
            </div>
            <div className="p-3 bg-gray-50 rounded">
              <p className="text-xs text-gray-500 uppercase">VRAM Usable</p>
              <p className="text-gray-800">
                {hardware.gpu ? hardware.gpu.vram_usable_mb + " MB (~90%)" : "—"}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default HardwarePage;
