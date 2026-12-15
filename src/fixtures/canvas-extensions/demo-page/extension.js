export function activate(host) {
  const disposePage = host.registerPage("hello", ({ container, path }) => {
    const wrapper = document.createElement("section");
    wrapper.style.cssText =
      "min-height:100%;padding:2rem;color:var(--oh-text-primary,#fff);background:var(--oh-color-base,#111);";

    const title = document.createElement("h1");
    title.textContent = "Hello from a Canvas Extension";
    title.style.cssText = "font-size:1.5rem;font-weight:600;";

    const detail = document.createElement("p");
    detail.textContent = path
      ? `Nested extension path: ${path}`
      : `Host API ${host.apiVersion} on backend ${host.backend.id}`;
    detail.style.cssText = "margin-top:0.75rem;opacity:0.75;";

    const bridgeStatus = document.createElement("p");
    bridgeStatus.dataset.testid = "demo-extension-app-backend-status";
    bridgeStatus.textContent = host.appBackendView
      ? "App backend view available"
      : "App backend view unavailable";

    wrapper.append(title, detail, bridgeStatus);
    container.append(wrapper);
    return () => wrapper.remove();
  });

  // Older Canvas releases have no conversation panels.
  const disposePanel = host.registerConversationPanel?.({
    id: "hello",
    title: "Hello",
    mount: ({ container, conversationId }) => {
      const wrapper = document.createElement("section");
      wrapper.dataset.testid = "demo-extension-conversation-panel";
      wrapper.style.cssText =
        "padding:1.5rem;color:var(--oh-text-primary,#fff);";

      const title = document.createElement("h2");
      title.textContent = "Hello from beside the chat";
      title.style.cssText = "font-size:1.125rem;font-weight:600;";

      const detail = document.createElement("p");
      detail.textContent = `Conversation ${conversationId}`;
      detail.style.cssText = "margin-top:0.5rem;opacity:0.75;";

      wrapper.append(title, detail);
      container.append(wrapper);
      return () => wrapper.remove();
    },
  });

  return () => {
    disposePanel?.();
    disposePage();
  };
}
