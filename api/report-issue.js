// Vercel serverless function: files a GitHub issue for SEDG's "Raise an issue" form, so users need no GitHub account.
// Needs the GITHUB_ISSUE_TOKEN environment variable in Vercel (a fine-grained token with Issues: read & write on this
// repository only). Without it the function answers 503 and the page falls back to opening a pre-filled GitHub issue.

const REPO = "siva-insights/synthstudy.github.io";
const ALLOWED_ORIGINS = new Set([
  "https://synthstudy.vercel.app",
  "https://synthstudy-git-pilot-siva-research.vercel.app"
]);
const LIMITS = { title: [5, 120], description: [10, 4000], details: [0, 3000] };
const RATE = { max: 5, windowMs: 10 * 60 * 1000 };   // per visitor, per server instance (best effort)
const recent = new Map();

function tooMany(ip) {
  const now = Date.now();
  const hits = (recent.get(ip) || []).filter(t => now - t < RATE.windowMs);
  hits.push(now);
  recent.set(ip, hits);
  return hits.length > RATE.max;
}

// Keep reports from pinging GitHub users or leaking anything that looks like an API key
function clean(text) {
  return String(text || "")
    .replace(/\r\n/g, "\n")
    .replace(/@(?=[A-Za-z0-9-])/g, "@​")
    .replace(/sk-(?:ant-|or-|proj-)?[A-Za-z0-9_\-]{8,}/g, "[API key hidden]")
    .replace(/AIza[0-9A-Za-z_\-]{20,}/g, "[API key hidden]")
    .replace(/(gh[pousr]_|github_pat_)[A-Za-z0-9_]{10,}/g, "[token hidden]")
    .trim();
}

module.exports = async function handler(req, res) {
  const origin = req.headers.origin || "";
  if (ALLOWED_ORIGINS.has(origin)) {
    res.setHeader("Access-Control-Allow-Origin", origin);
    res.setHeader("Vary", "Origin");
  }
  if (req.method === "OPTIONS") { res.status(204).end(); return; }
  if (req.method !== "POST") { res.status(405).json({ error: "method_not_allowed" }); return; }
  if (!ALLOWED_ORIGINS.has(origin)) { res.status(403).json({ error: "forbidden_origin" }); return; }

  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : (req.body || {});
  // Hidden "website" field: people never fill it in, bots usually do. Pretend success.
  if (body.website) { res.status(200).json({ ok: true }); return; }

  const title = clean(body.title).replace(/\s+/g, " ");
  const description = clean(body.description);
  const details = clean(body.details);
  for (const [field, [min, max]] of Object.entries(LIMITS)) {
    const value = { title, description, details }[field];
    if (value.length < min || value.length > max) {
      res.status(400).json({ error: "invalid_" + field, message: `${field} must be ${min}-${max} characters` });
      return;
    }
  }

  const ip = String(req.headers["x-forwarded-for"] || req.socket?.remoteAddress || "unknown").split(",")[0].trim();
  if (tooMany(ip)) { res.status(429).json({ error: "rate_limited", message: "Too many reports. Please try again later." }); return; }

  const token = process.env.GITHUB_ISSUE_TOKEN;
  if (!token) { res.status(503).json({ error: "not_configured" }); return; }

  let issueBody = `**What happened**\n${description}\n`;
  if (details) issueBody += `\n---\n**Technical details** (added by SEDG)\n${details}\n`;
  issueBody += `\n_Submitted from SEDG's "Raise an issue" tab (${origin.replace("https://", "")})._`;

  try {
    const response = await fetch(`https://api.github.com/repos/${REPO}/issues`, {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${token}`,
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "SEDG issue reporter"
      },
      body: JSON.stringify({ title: `[SEDG] ${title}`, body: issueBody, labels: ["user report"] })
    });
    if (!response.ok) {
      console.error("GitHub issue creation failed", response.status, (await response.text()).slice(0, 300));
      res.status(502).json({ error: "github_error" });
      return;
    }
    const issue = await response.json();
    res.status(201).json({ ok: true, number: issue.number, url: issue.html_url });
  } catch (error) {
    console.error("GitHub issue creation error", error);
    res.status(502).json({ error: "github_unreachable" });
  }
};
