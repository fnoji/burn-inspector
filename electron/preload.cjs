const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronBridge', {
  isElectron: true,
  onOpenImage(callback) {
    ipcRenderer.on('app:open-image', (_event, payload) => {
      callback(payload);
    });
  },
  probeVideoFps(videoUint8) {
    return ipcRenderer.invoke('app:probe-fps', videoUint8);
  },
  normalizeVideo(videoUint8) {
    return ipcRenderer.invoke('app:normalize-video', videoUint8);
  },
  remuxVideoAudio(cleanedUint8, origUint8) {
    return ipcRenderer.invoke('app:remux-audio', cleanedUint8, origUint8);
  },
});
