// Captures the composer in Electron (the desktop app's runtime) with the app's
// real preload, against a mock-API Canvas:
//   VITE_MOCK_API=true npx react-router dev --port <port> --strictPort
//   node .pr/desktop-dictation/evidence.mjs <before|after> <port>
import { _electron as electron } from "playwright";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const [label, port] = process.argv.slice(2);
const dir = fileURLToPath(new URL(".", import.meta.url));
const origin = `http://localhost:${port}`;
const backend = {
  id: "local",
  name: "Local",
  host: origin,
  apiKey: "",
  kind: "local",
};

async function capture(scenario, { endpoint, denyMedia }) {
  const app = await electron.launch({
    args: [`${dir}electron-harness.cjs`],
    env: {
      ...process.env,
      CANVAS_URL: `${origin}/conversations/1`,
      USER_DATA: mkdtempSync(join(tmpdir(), "dictation-evidence-")),
      DENY_MEDIA: denyMedia ? "1" : "0",
    },
  });
  const page = await app.firstWindow();
  await page.evaluate(
    ({ backend, endpoint }) => {
      const active = JSON.stringify({ backendId: backend.id, orgId: null });
      localStorage.setItem("openhands-onboarded", "1");
      localStorage.setItem("openhands-backends", JSON.stringify([backend]));
      localStorage.setItem("openhands-active-backend", active);
      sessionStorage.setItem("openhands-active-backend", active);
      if (endpoint) {
        localStorage.setItem(
          "openhands-transcription-endpoint",
          JSON.stringify(endpoint),
        );
      }
    },
    { backend, endpoint },
  );
  await page.reload();
  await page.waitForSelector('[data-testid="chat-interface"]', {
    timeout: 60_000,
  });
  // The composer stays read-only until the mock backend has an LLM profile;
  // retry, since the app may refetch before the mock has it.
  const llmBanner = page.getByText("Your LLM isn't set up yet");
  for (let attempt = 0; attempt < 5; attempt += 1) {
    await page.evaluate(async () => {
      const post = (path, body) =>
        fetch(path, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(body),
        });
      await post("/api/profiles/mock", {
        llm: { model: "openai/gpt-4o", api_key: "mock" },
      });
      await post("/api/profiles/mock/activate", {});
      const { queryClient } = await import("/src/query-client-config.ts");
      await queryClient.invalidateQueries();
    });
    await page.waitForTimeout(5_000);
    if ((await llmBanner.count()) === 0) break;
  }
  const consent = page.getByRole("button", { name: "Confirm preferences" });
  await consent.click({ timeout: 30_000 }).catch(() => {});
  await consent.waitFor({ state: "hidden", timeout: 30_000 });

  const mic = page.getByTestId("chat-dictation-button");
  const hasMic = (await mic.count()) > 0;
  let toast = "";
  if (hasMic) {
    await mic.click({ timeout: 60_000 }).catch(async (error) => {
      await page.screenshot({ path: `${dir}${scenario}-${label}-failure.png` });
      throw error;
    });
    const alert = page.getByText(/Dictation failed|Microphone access/);
    await alert.first().waitFor({ timeout: 30_000 });
    toast = await alert.first().innerText();
    await page.waitForTimeout(1_000); // let the toast finish sliding in
  }
  await page.screenshot({
    path: `${dir}${scenario}-${label}.png`,
    clip: { x: 300, y: 0, width: 980, height: 800 },
  });
  console.log(JSON.stringify({ scenario, label, micButton: hasMic, toast }));
  await app.close();
}

await capture("no-endpoint", {});
await capture("denied", {
  endpoint: { baseUrl: "http://localhost:9000/v1" },
  denyMedia: true,
});
