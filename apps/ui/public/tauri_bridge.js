const unlisteners = new Map();
let nextListenerId = 1;
let crashReported = false;

function tauri() {
  const api = window.__TAURI__;
  if (!api?.core || !api?.event || !api?.window) {
    throw new Error("Tauri frontend API is unavailable");
  }
  return api;
}

// Commands without input take no arguments, so `request` is sent only when there is one. The
// page sends `()` as null.
export async function invokeTyped(command, request) {
  const args = request == null ? {} : { request };
  return await tauri().core.invoke(command, args);
}

// Called while the page's WebAssembly panics, so it must not throw and nothing can await it. The
// desktop answers whether to reload, since the page forgets how often it did. Later crashes on
// the same page only follow from the first.
export function reportPageCrash(message) {
  if (crashReported) return;
  crashReported = true;
  invokeTyped("report_page_crash", message)
    .then((reload) => reload && window.location.reload())
    .catch((error) => console.error(message, error));
}

// Code that WebKit compiled wrongly mostly stops with a trap such as an out-of-bounds access,
// which skips Rust's panic hook. A panic ends in a trap too, after its hook has reported it.
export function reportTraps() {
  const report = (error) => {
    if (error instanceof WebAssembly.RuntimeError) reportPageCrash(String(error));
  };
  window.addEventListener("error", (event) => report(event.error));
  window.addEventListener("unhandledrejection", (event) => report(event.reason));
}

// Wraps a command's audio bytes in a Blob that stays in this window. No URL is made here: a
// player closed while the bytes load would never revoke it, so the caller asks objectUrl for
// one only when it is still there to play it.
export async function audioBlob(command, request) {
  const bytes = await tauri().core.invoke(command, { request });
  return new Blob([bytes], { type: "audio/wav" });
}

// An object URL an <audio> element can play; the caller revokes it when the player goes away.
export function objectUrl(blob) {
  return URL.createObjectURL(blob);
}

export function revokeObjectUrl(url) {
  URL.revokeObjectURL(url);
}

export async function listenTyped(name, callback) {
  const unlisten = await tauri().event.listen(name, (event) => callback(event.payload));
  const id = nextListenerId++;
  unlisteners.set(id, unlisten);
  return id;
}

export function unlistenTyped(listenerId) {
  const unlisten = unlisteners.get(listenerId);
  if (unlisten) {
    unlisteners.delete(listenerId);
    unlisten();
  }
}

export function currentWindowLabel() {
  return window.__TAURI__?.window?.getCurrentWindow?.().label
    ?? new URLSearchParams(window.location.search).get("window")
    ?? "settings";
}

export function resetSettingsScroll() {
  const content = document.querySelector(".settings-content");
  if (content) {
    content.scrollTop = 0;
  }
  window.scrollTo(0, 0);
}

const SCROLL_IDLE_MS = 900;
let scrollTracked = false;

// Marks whatever scrolls with `is-scrolling` until it has been still for a moment, so the
// stylesheet can fade the scrollbar thumb in and out.
export function trackScrollActivity() {
  if (scrollTracked) {
    return;
  }
  scrollTracked = true;
  const timers = new WeakMap();
  document.addEventListener(
    "scroll",
    (event) => {
      const target =
        event.target instanceof Element ? event.target : document.documentElement;
      clearTimeout(timers.get(target));
      target.classList.add("is-scrolling");
      timers.set(
        target,
        setTimeout(() => target.classList.remove("is-scrolling"), SCROLL_IDLE_MS),
      );
    },
    { capture: true, passive: true },
  );
}

export function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function documentHidden() {
  return document.hidden;
}

export function viewportHeight() {
  return window.innerHeight;
}

export function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") {
    root.dataset.theme = theme;
  } else {
    delete root.dataset.theme;
  }
}

// The desktop adds `opaque` to the URL of every window it couldn't make transparent; each
// window's styles give `[data-opaque]` a look that needs no see-through pixels.
export function markOpaqueWindow() {
  if (new URLSearchParams(window.location.search).has("opaque")) {
    document.documentElement.dataset.opaque = "";
  }
}

// Window chrome. The desktop leaves the main window undecorated where the page draws its own
// titlebar, and keeps the native macOS buttons over the page, so the page asks the window
// rather than guessing from the platform.
export function hostPlatform() {
  const agent = window.navigator?.userAgent ?? "";
  if (agent.includes("Windows")) {
    return "windows";
  }
  if (agent.includes("Macintosh")) {
    return "macos";
  }
  return agent.includes("Linux") ? "linux" : "other";
}

// "drawn": the page draws the titlebar and its buttons. "overlay": the page draws a drag strip
// under macOS's own buttons. "native": the OS frame is there and the page adds nothing.
export async function windowFrame() {
  if (!(await tauri().window.getCurrentWindow().isDecorated())) {
    return "drawn";
  }
  return hostPlatform() === "macos" ? "overlay" : "native";
}

export async function minimizeWindow() {
  await tauri().window.getCurrentWindow().minimize();
}

export async function toggleMaximizeWindow() {
  await tauri().window.getCurrentWindow().toggleMaximize();
}

// A close request, not a destroy: the desktop hides the window to the tray and keeps its geometry.
export async function closeWindow() {
  await tauri().window.getCurrentWindow().close();
}

// Calls back with whether the window is maximized now and after every resize, which includes a
// maximize from the titlebar double-click or a keyboard shortcut.
export async function listenMaximized(callback) {
  const current = tauri().window.getCurrentWindow();
  const report = async () => callback(await current.isMaximized());
  const unlisten = await current.onResized(report);
  const id = nextListenerId++;
  unlisteners.set(id, unlisten);
  try {
    await report();
  } catch (error) {
    unlistenTyped(id);
    throw error;
  }
  return id;
}
