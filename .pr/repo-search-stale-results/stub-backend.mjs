import http from "node:http";

const SEARCH_DELAY_MS = 4000;
const server = http.createServer((req, res) => {
  const url = new URL(req.url, "http://127.0.0.1:8000");
  if (url.pathname === "/api/v1/git/repositories/search") {
    setTimeout(() => {
      const query = url.searchParams.get("query") || "owner/repo";
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({
        items: [{
          id: "evidence-repo-1",
          full_name: query.includes("/") ? query : "owner/repo",
          git_provider: "github",
          is_public: true,
          main_branch: "main",
        }],
        next_page_id: null,
      }));
    }, SEARCH_DELAY_MS);
    return;
  }
  res.writeHead(404, { "content-type": "application/json" });
  res.end("{}");
});
server.listen(8000, "127.0.0.1", () => console.log("stub on 8000"));
