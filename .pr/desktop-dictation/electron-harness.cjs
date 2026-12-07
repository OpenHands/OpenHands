// Minimal desktop window for the evidence run: the app's real preload
// (window.desktopShell) in front of a mock-API Canvas at CANVAS_URL, with a
// fresh profile in USER_DATA.
// DENY_MEDIA=1 refuses the microphone, as a denied OS permission does.
const { app, BrowserWindow, ipcMain, session } = require("electron");
const { join } = require("node:path");

// A fresh profile per run and a fake microphone, so no real device or OS
// prompt is involved.
app.setPath("userData", process.env.USER_DATA);
app.commandLine.appendSwitch("use-fake-device-for-media-stream");

ipcMain.on("window:full-screen:get", (event) => {
  event.returnValue = false;
});

app.whenReady().then(() => {
  if (process.env.DENY_MEDIA === "1") {
    session.defaultSession.setPermissionRequestHandler(
      (_webContents, permission, callback) => callback(permission !== "media"),
    );
  }
  const win = new BrowserWindow({
    width: 1280,
    height: 800,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      preload: join(__dirname, "../../electron/preload-main.cjs"),
    },
  });
  win.loadURL(process.env.CANVAS_URL);
});
