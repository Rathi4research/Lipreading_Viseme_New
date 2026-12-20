"""Systematic literature search for the novelty check (OpenAlex + arXiv), with a full log.

    python scripts/lit_search.py --out-dir ../Lipreading_Artifact/literature_search

Each query has an id, a group (the methodological claim it tests), an OpenAlex search string and an arXiv query. Results (title,
year, venue, DOI/arXiv id, abstract) are saved to results.json; queries and counts to search_log.md. Screening is done separately by
reading the abstracts (screening.md).
"""
import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "mailto:research@example.com (literature review)"}

QUERIES = [
    # ---- G1: interventions on gates / attention in trained models
    ("G1a", "ablation of learned gate: replacing gate weights with constants in gated multimodal fusion",
     'abs:"gated" AND abs:"fusion" AND abs:"ablation" AND abs:"constant"'),
    ("G1b", "does the learned fusion gate matter input-independent gate multimodal",
     'abs:"fusion gate" AND (abs:"input-independent" OR abs:"static weights" OR abs:"fixed weights")'),
    ("G1c", "gate collapse degenerate gate multimodal fusion modality weights analysis",
     'abs:"gate" AND abs:"collapse" AND abs:"modality"'),
    ("G1d", "random routing versus learned router mixture of experts ablation",
     'abs:"router" AND (abs:"random routing" OR abs:"fixed routing") AND abs:"mixture of experts"'),
    ("G1e", "attention weights permutation counterfactual test is attention explanation",
     'abs:"attention" AND (abs:"permut" OR abs:"counterfactual") AND abs:"explanation"'),
    ("G1f", "shuffle attention across examples ablation reliance of model on attention",
     'abs:"attention" AND abs:"shuffl" AND abs:"ablat"'),
    ("G1g", "mean ablation resample ablation activation patching causal intervention neural network components",
     '(abs:"mean ablation" OR abs:"resample ablation" OR abs:"activation patching")'),
    ("G1h", "audio-visual speech recognition modality reliance analysis gate weights fixed",
     'abs:"audio-visual speech recognition" AND (abs:"modality weights" OR abs:"gate") AND (abs:"analysis" OR abs:"ablation")'),
    # ---- G2: language-model fusion and auxiliary supervision
    ("G2a", "cold fusion shallow fusion gating language model speech recognition ablation analysis",
     '(abs:"cold fusion" OR abs:"shallow fusion") AND abs:"gate"'),
    ("G2b", "lipreading contribution of language model ablation without language model unseen speakers",
     '(abs:"lipreading" OR abs:"lip reading") AND abs:"language model" AND abs:"ablation"'),
    ("G2c", "auxiliary word-level or frame-level loss improves CTC lipreading ablation",
     '(abs:"lipreading" OR abs:"lip reading") AND abs:"auxiliary" AND (abs:"loss" OR abs:"supervision")'),
    ("G2d", "visual speech recognition language model fusion ambiguity homophenes context",
     '(abs:"visual speech recognition" OR abs:"lipreading") AND abs:"homophene" AND abs:"language"'),
    # ---- G3: reporting gate statistics across scales
    ("G3a", "multi-scale temporal fusion scale attention analysis gate weight reporting",
     'abs:"multi-scale" AND abs:"scale attention" AND abs:"fusion" AND abs:"gate"'),
    ("G3b", "adaptive fusion weights analysis whether weights actually vary with input",
     'abs:"adaptive fusion" AND abs:"weights" AND (abs:"vary" OR abs:"input-dependent" OR abs:"static")'),
    # ---- G4: statistical protocol
    ("G4a", "bootstrap confidence intervals significance word error rate speech recognition paired",
     'abs:"bootstrap" AND abs:"word error rate" AND abs:"significance"'),
    ("G4b", "random seed variance neural network training ablation conclusions unreliable",
     'abs:"random seed" AND abs:"variance" AND (abs:"ablation" OR abs:"comparison")'),
    ("G4c", "statistical significance testing in lip reading or visual speech recognition",
     '(abs:"lip reading" OR abs:"lipreading" OR abs:"visual speech recognition") AND abs:"statistical significance"'),
    # ---- G6: specific prior art that could undercut novelty
    ("G6a", "dynamic stream weights versus static stream weights audio-visual speech recognition reliability",
     'abs:"stream weights" AND abs:"audio-visual"'),
    ("G6b", "bootstrap estimates confidence intervals ASR performance evaluation significance",
     '(abs:"bootstrap" OR abs:"McNemar") AND abs:"speech recognition" AND abs:"confidence interval"'),
    ("G6c", "LSTM gates ablation which gates are necessary search space odyssey minimal gated unit",
     '(abs:"LSTM" OR abs:"GRU") AND abs:"gates" AND (abs:"ablation" OR abs:"removing")'),
    ("G6d", "simple fusion versus cold fusion language model gating no benefit",
     'abs:"language model" AND abs:"fusion" AND abs:"sequence-to-sequence" AND (abs:"simple" OR abs:"cold fusion")'),
    ("G6e", "fixed random routing hash layers mixture of experts competitive with learned routing",
     '(abs:"hash" OR abs:"random") AND abs:"routing" AND abs:"mixture"'),
    ("G6f", "simple concatenation late fusion competitive with sophisticated multimodal fusion benchmark",
     'abs:"multimodal" AND abs:"fusion" AND (abs:"concatenation" OR abs:"late fusion") AND (abs:"simple" OR abs:"surprisingly")'),
    ("G6g", "approximate statistical tests comparing supervised classification learning algorithms McNemar",
     'abs:"McNemar" AND abs:"classification" AND abs:"statistical tests"'),
    ("G6h", "accounting for variance in machine learning benchmarks seeds",
     'abs:"variance" AND abs:"benchmark" AND abs:"seeds" AND abs:"machine learning"'),
    ("G6i", "intermediate or auxiliary CTC loss multitask lip reading phoneme viseme auxiliary supervision",
     '(abs:"lip" AND abs:"CTC") AND (abs:"auxiliary" OR abs:"multi-task" OR abs:"intermediate")'),
    ("G6j", "attention mean ablation frozen attention reliance language model heads pruning are sixteen heads better than one",
     'abs:"attention heads" AND (abs:"prun" OR abs:"ablat")'),
    # ---- G5: ambiguity / reliability signals in lipreading
    ("G5a", "viseme ambiguity score uncertainty lip reading",
     '(abs:"viseme" AND abs:"ambiguity") AND (abs:"lip reading" OR abs:"lipreading" OR abs:"visual speech")'),
    ("G5b", "uncertainty estimation visual speech recognition frame reliability",
     '(abs:"uncertainty" OR abs:"reliability") AND (abs:"visual speech recognition" OR abs:"lip reading" OR abs:"lipreading") AND abs:"frame"'),
    ("G5c", "frame quality face detection confidence lip reading robustness missing frames",
     '(abs:"lip reading" OR abs:"lipreading" OR abs:"visual speech") AND abs:"missing frames"'),
    ("G5d", "reliability scoring modality gating corrupted audio-visual speech recognition",
     'abs:"reliability" AND abs:"audio-visual speech recognition" AND (abs:"gating" OR abs:"gate" OR abs:"scoring")'),
    ("G5e", "homophene analysis lip reading letter confusion error analysis",
     '(abs:"homophene" OR abs:"homophenes") AND (abs:"lip reading" OR abs:"lipreading")'),
]


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout).read()


def inv(ix):
    if not ix:
        return ""
    pos = {}
    for w, ps in ix.items():
        for p in ps:
            pos[p] = w
    return " ".join(pos[i] for i in sorted(pos))


def openalex(q, n=15):
    url = ("https://api.openalex.org/works?search=" + urllib.parse.quote(q) + f"&per-page={n}"
           "&select=id,title,publication_year,primary_location,cited_by_count,doi,abstract_inverted_index,type")
    d = json.loads(get(url))
    out = []
    for w in d["results"]:
        loc = (w.get("primary_location") or {}).get("source") or {}
        out.append({"source": "openalex", "id": w["id"], "title": w["title"], "year": w["publication_year"],
                    "venue": loc.get("display_name", ""), "cites": w["cited_by_count"], "doi": w.get("doi"),
                    "abstract": inv(w.get("abstract_inverted_index"))})
    return d["meta"]["count"], out


def arxiv(q, n=15):
    url = "https://export.arxiv.org/api/query?search_query=" + urllib.parse.quote(q) + f"&max_results={n}&sortBy=relevance"
    root = ET.fromstring(get(url))
    ns = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
    total = int(root.find("o:totalResults", ns).text)
    out = []
    for e in root.findall("a:entry", ns):
        out.append({"source": "arxiv", "id": e.find("a:id", ns).text, "title": " ".join(e.find("a:title", ns).text.split()),
                    "year": int(e.find("a:published", ns).text[:4]), "venue": "arXiv", "cites": None, "doi": None,
                    "abstract": " ".join(e.find("a:summary", ns).text.split())})
    return total, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="literature_search")
    ap.add_argument("--n", type=int, default=15)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    results, log = [], ["# Search log", "", f"Run date: {time.strftime('%Y-%m-%d')}. Sources: OpenAlex (title/abstract/full-text search) and arXiv (abstract search). "
                        f"Top {args.n} results per query and source.", "",
                        "| id | source | hits | query |", "|---|---|---|---|"]
    for qid, oa_q, ax_q in QUERIES:
        for src, fn, q in (("openalex", openalex, oa_q), ("arxiv", arxiv, ax_q)):
            try:
                total, items = fn(q, args.n)
            except Exception as e:  # keep going, record the failure
                total, items = -1, []
                print("ERR", qid, src, e)
            for it in items:
                it["query_id"] = qid
            results += items
            log.append(f"| {qid} | {src} | {total} | {q} |")
            print(qid, src, total, len(items), flush=True)
            time.sleep(4 if src == "arxiv" else 1.2)
    json.dump(results, open(os.path.join(args.out_dir, "results.json"), "w"), indent=1)
    open(os.path.join(args.out_dir, "search_log.md"), "w").write("\n".join(log) + "\n")
    uniq = {}
    for r in results:
        k = (r["title"] or "").lower().strip()
        uniq.setdefault(k, r)
    print("total records", len(results), "unique titles", len(uniq))


if __name__ == "__main__":
    main()
