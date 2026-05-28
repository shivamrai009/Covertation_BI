/**
 * Silence Node DEP0060 from Next.js bundled http-proxy (rewrite proxy in dev).
 * Safe no-op if file missing or already patched. See vercel/next.js#74460
 */
const fs = require("fs");
const path = require("path");

const target = path.join(__dirname, "../node_modules/next/dist/compiled/http-proxy/index.js");
if (!fs.existsSync(target)) {
  process.exit(0);
}

let src = fs.readFileSync(target, "utf8");
const patched = src.replace(/r\(837\)\._extend/g, "Object.assign");
if (patched === src) {
  process.exit(0);
}

fs.writeFileSync(target, patched);
console.log("patched next/dist/compiled/http-proxy (DEP0060 util._extend → Object.assign)");
