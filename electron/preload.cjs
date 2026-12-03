const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronBridge', {
  isElectron: true,
  onOpenImage(callback) {
    ipcRenderer.on('app:open-image', (_event, payload) => {
      callback(payload);
    });
  },
});
