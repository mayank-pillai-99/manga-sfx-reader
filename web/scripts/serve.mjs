// Serve the built site in out/ on this machine, with the headers Vercel is told to send in vercel.json.
import { createReadStream, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";

const root = path.resolve("out"), port = Number(process.env.PORT ?? 3000);
const headers = Object.fromEntries(JSON.parse(readFileSync("vercel.json", "utf8")).headers[0].headers.map((h) => [h.key, h.value]));
const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".jpg": "image/jpeg", ".png": "image/png", ".svg": "image/svg+xml", ".ico": "image/x-icon" };

createServer((request, reply) => {
  let file = path.join(root, decodeURIComponent(new URL(request.url, "http://localhost").pathname));
  if (file !== root && !file.startsWith(root + path.sep)) return reply.writeHead(403).end();
  if (statSync(file, { throwIfNoEntry: false })?.isDirectory()) file = path.join(file, "index.html");
  const found = statSync(file, { throwIfNoEntry: false });
  if (!found) return reply.writeHead(404, headers).end("Not found");
  reply.writeHead(200, { ...headers, "Content-Type": types[path.extname(file)] ?? "application/octet-stream", "Content-Length": found.size });
  createReadStream(file).pipe(reply);
}).listen(port, "127.0.0.1", () => console.log(`http://localhost:${port}`));
