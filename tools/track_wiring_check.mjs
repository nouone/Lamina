// tools/track_wiring_check.mjs - the build-time guard for the serve loop's cache-tracking gate (the
// 2026-12-05 regression: a replacement edit dropped `rq.track = pcache->enabled() && !gq.utility;` from
// src/program/serve_loop.cpp, silently disabling every request's cache tracking - no pills, no parking,
// no reuse - while everything still compiled and the isolated cache tests still passed).  The wire-level
// halves are covered by engine_peer_test; this checks the gate itself, where no test can reach it.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = readFileSync(join(root, "src", "program", "serve_loop.cpp"), "utf8");

const failures = [];
const require = (needle, what) => {
  if (!src.includes(needle)) failures.push(`missing in serve_loop.cpp: ${what} (${needle})`);
};

// the tracking gate: on for every request, off for utility=1
require("rq.track = pcache->enabled() && !gq.utility;", "the tracking gate");
// the gate's consumers are still wired (a dropped assignment is only caught here because its readers live on)
const has = (re, what) => {
  if (!re.test(src)) failures.push(`missing in serve_loop.cpp: ${what}`);
};
has(/if \(rq\.track\)\s*\n\s*pcache->set_identity\(/, "set_identity under the gate");
has(/if \(rq\.track\) print_cache\(\);/, "the per-request CACHE line");
has(/rq\.track \? pcache->prepare\(\) : nullptr/, "checkpoint preparation under the gate");

// the utility flag's other half: parse_gen reads it (engine_peer_test checks the parse; this keeps the
// two halves pinned together)
const parse = readFileSync(join(root, "src", "program", "serve_io.cpp"), "utf8");
if (!parse.includes('key == "utility"')) failures.push('missing in serve_io.cpp: the utility key branch');
if (!parse.includes("r.utility = val == \"1\" || val == \"true\";"))
  failures.push("missing in serve_io.cpp: the utility assignment");
const gen = readFileSync(join(root, "src", "server", "engine.cpp"), "utf8");
if (!gen.includes('send("GEN 48 utility=1 " + id_list());'))
  failures.push("missing in engine.cpp: the title GEN's utility=1 send");

if (failures.length) {
  console.error("track_wiring_check: FAILED");
  for (const f of failures) console.error("  " + f);
  process.exit(1);
}
console.log("track_wiring_check: ok");