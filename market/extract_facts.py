"""
Step 16: turn fetched page text into structured facts (rule-based extraction, no AI model involved).
Logic:
  1. Input: the page text saved by fetch_sources.py (market/snapshots/<source_id>.txt) and market/fetch_log.csv.
  2. Rules (regular expressions with context checks) find facts and read value, range, unit and period from the sentence:
       interest_rate_pa, processing_fee_pct, processing_fee_inr, loan_amount_inr, tenure_months,
       credit_cost_pct, gross_npa_pct, net_npa_pct, provision_coverage_pct, delinquency_90dpd_pct, write_off_inr_crore, cost_of_borrowing_pct.
     A level metric (such as credit cost) takes only the percentages after its keyword and before the next keyword or sentence end,
     and reads the period (FY25, nine months ended December 2025, as on March 31 2023) written next to each value.
  3. One computed metric: gross_revenue_pct_of_loan_computed = interest on a 12-month reducing-balance loan at the extracted rate, plus the
     extracted processing fee, per 100 lent. It is computed by code, never typed in.
  4. Output market/extracted_facts.csv: one row per fact with source, lender, value, period, the exact matched text (value_text) and the sentence
     it came from. Every value_text must appear inside its snippet (the loader checks this), so each number can be traced to the page.
  5. --evaluate compares the extractor with the hand-labelled rows in lender_benchmark.csv and rbi_evidence.csv: for each hand-labelled number
     whose page was fetched, did the extractor find the same number on that page? It prints the hit rate and lists the misses.
Run from the project folder (after fetch_sources.py):
    python market/extract_facts.py --selftest       tests the rules on example sentences (no internet needed)
    python market/extract_facts.py                  extract from all fetched pages, then compare with the hand labels
"""
import argparse
import csv
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshots"
NUM = r"(\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
PCT = re.compile(r"(\d+(?:\.\d+)?)\s?(?:%|per ?cent)", re.I)
PERIOD = re.compile(r"(?:[Tt]he )?(?:[Nn]ine|[Ss]ix|[Tt]hree|[Tt]welve) months ended [A-Za-z]+ \d{4}|H[12] ?FY ?\d{2,4}|[Qq][1-4] ?FY ?\d{2,4}|FY ?\d{2,4}|[Ff]iscals? \d{4}"
                    r"|(?:[Aa]s (?:on|of|at) )?[A-Z][a-z]+ \d{1,2}, \d{4}|(?:[Aa]s (?:on|of|at) |[Ee]nd[- ])[A-Z][a-z]+ \d{4}")
CLAUSE_END = re.compile(r"(?<=[a-z\)%0-9])\.\s+(?=[A-Z])")
LEVELS = {
    "credit_cost_pct": r"credit costs?",
    "gross_npa_pct": r"gross (?:NPA|non[- ]performing assets?)|\bGNPAs?\b|\bGS3\b|gross stage[- ]?3",
    "net_npa_pct": r"net (?:NPA|non[- ]performing assets?)|\bNNPAs?\b",
    "provision_coverage_pct": r"provision(?:ing)? coverage(?: ratio)?|\bPCR\b",
    "delinquency_90dpd_pct": r"\b90\+? ?dpd",
    "vintage_delinquency_pct": r"vintage delinquenc(?:y|ies)",
    "cost_of_borrowing_pct": r"average cost of (?:borrowings?|funds?)|(?:weighted average )?cost of (?:borrowings?|funds)",
}
BOUNDS = {"credit_cost_pct": (0, 15), "gross_npa_pct": (0, 25), "net_npa_pct": (0, 15), "provision_coverage_pct": (20, 100),
          "delinquency_90dpd_pct": (0, 30), "vintage_delinquency_pct": (0, 30), "cost_of_borrowing_pct": (3, 25)}      # sanity limits: a value outside is almost surely a misread (for example 74% credit cost)
MONEY = r"(?:₹|Rs\.?|INR)\s?" + NUM + r"\s?(lakhs?|lacs?|crores?|cr\b|k\b|l\b)?"

def money(num, unit):
    v = float(num.replace(",", ""))
    u = (unit or "").lower()
    return v * 1e3 if u == "k" else v * 1e5 if u == "l" or u.startswith(("lakh", "lac")) else v * 1e7 if u.startswith(("crore", "cr")) else v

def f(x):
    return float(x.replace(",", ""))

def fact(metric, low, high, unit, period, vtext, s, e):
    return {"metric": metric, "low": low, "high": high, "unit": unit, "period": period, "value_text": vtext, "s": s, "e": e}

def extract_text(t):
    out, spans = [], []
    # --- level metrics: percentages after the keyword, up to the next keyword or sentence end
    keys = sorted([(m.start(), m.end(), metric) for metric, kw in LEVELS.items() for m in re.finditer(kw, t, re.I)])
    for i, (ks, ke, metric) in enumerate(keys):
        stop = min([ke + 260] + [k[0] for k in keys[i + 1:] if k[0] >= ke])
        cut = CLAUSE_END.search(t[ke:stop])
        if cut:
            stop = ke + cut.start() + 1
        pcts = [m for m in PCT.finditer(t, ke, stop) if float(m.group(1)) <= 100]
        for j, pm in enumerate(pcts):
            nxt = pcts[j + 1].start() if j + 1 < len(pcts) else min(pm.end() + 45, len(t))
            pre = t[max(0, ks - 70): ks + 1]                # one extra character so a sentence end just before the keyword is seen
            for sb in CLAUSE_END.finditer(pre):
                pre = pre[sb.end():]                       # a period written before the keyword counts only if it is in the same sentence
            pre = pre[:-1] if pre else pre
            if "%" in pre:
                pre = ""                                   # a percentage before the keyword means any period there belongs to that other value
            per = PERIOD.search(t[pm.end(): max(pm.end(), min(nxt, pm.end() + 60))]) or PERIOD.search(pre)
            period = re.sub(r"^[Tt]he ", "", per.group(0).strip()) if per else ""
            v = float(pm.group(1))
            if not BOUNDS[metric][0] <= v <= BOUNDS[metric][1]:
                continue
            out.append(fact(metric, v, v, "pct", period, pm.group(0), ks, pm.end()))
    # --- interest rate: range first, then single values
    for m in re.finditer(r"(\d{1,2}(?:\.\d+)?)\s?%?\s*(?:p\.?a\.?|per annum|per year)?\s*(?:to|-|–|—)\s*(\d{1,2}(?:\.\d+)?)\s?%\s*(?:p\.?a\.?|per annum|per year)?", t, re.I):
        before = t[max(0, m.start() - 100): m.start()]
        if re.search(r"interest|rate", before, re.I) and not re.search(r"fee|charge", t[max(0, m.start() - 40): m.start()], re.I) and not re.search(r"APR[^a-z]{0,25}$", before, re.I):
            out.append(fact("interest_rate_pa", f(m.group(1)), f(m.group(2)), "pct per year", "", m.group(0).strip(), m.start(), m.end())); spans.append((m.start(), m.end()))
    for m in re.finditer(r"(interest rates?|rate of interest)([^.%\d]{0,50}?)(\d{1,2}(?:\.\d+)?)\s?%\s*(?:p\.?a\.?|per annum|per year)?", t, re.I):
        if any(a <= m.start(3) < b for a, b in spans):
            continue
        mid, v = m.group(2).lower(), f(m.group(3))
        lo, hi = (v, "") if re.search(r"start|from|low", mid) else ("", v) if re.search(r"up ?to|max", mid) else (v, v)
        out.append(fact("interest_rate_pa", lo, hi, "pct per year", "", m.group(0).strip(), m.start(), m.end()))
    # --- processing fee
    for m in re.finditer(r"processing fees?((?:incl\.|[^.%\d₹]){0,60}?)(\d{1,2}(?:\.\d+)?)\s?%(?:\s*(?:to|-|–|—|and)\s*(\d{1,2}(?:\.\d+)?)\s?%)?", t, re.I):
        mid, a = m.group(1).lower(), f(m.group(2))
        lo, hi = (a, f(m.group(3))) if m.group(3) else ("", a) if re.search(r"up ?to|max", mid) else (a, "") if re.search(r"start|from", mid) else (a, a)
        out.append(fact("processing_fee_pct", lo, hi, "pct of loan", "", m.group(0).strip(), m.start(), m.end()))
    for m in re.finditer(r"processing fees?(?:incl\.|[^.%\d₹]){0,60}?(?:₹|Rs\.?|INR)\s?" + NUM, t, re.I):
        v = f(m.group(1)); out.append(fact("processing_fee_inr", "", v, "INR", "", m.group(0).strip(), m.start(), m.end()))
    # --- loan amount and tenure
    for m in re.finditer(MONEY + r"\s*(?:to|-|–|—)\s*(?:₹|Rs\.?|INR)?\s?" + NUM + r"\s?(lakhs?|lacs?|crores?|cr\b|k\b|l\b)?", t, re.I):
        u1, u2 = m.group(2) or m.group(4), m.group(4)
        lo, hi = money(m.group(1), u1), money(m.group(3), u2)
        if hi >= 1000 and lo < hi and re.search(r"loan|amount", t[max(0, m.start() - 100): m.end() + 100], re.I):
            out.append(fact("loan_amount_inr", lo, hi, "INR", "", m.group(0).strip(), m.start(), m.end()))
    for m in re.finditer(r"(?:loans?|amounts?)[^.]{0,50}?up ?to\s*" + MONEY, t, re.I):
        out.append(fact("loan_amount_inr", "", money(m.group(1), m.group(2)), "INR", "", m.group(0).strip(), m.start(), m.end()))
    for m in re.finditer(r"(\d{1,3})\s?(?:to|-|–|—)\s?(\d{1,3})\s?months?", t, re.I):
        if int(m.group(1)) < int(m.group(2)):
            out.append(fact("tenure_months", float(m.group(1)), float(m.group(2)), "months", "", m.group(0), m.start(), m.end()))
    # --- APR, and the "Min ... Max ..." calculator layout used by lender sites
    for m in re.finditer(r"\bAPR\b[^.%\d]{0,30}?(up ?to\s*)?(\d{1,2}(?:\.\d+)?)\s?%(?:\s*(?:to|-|–|—)\s*(\d{1,2}(?:\.\d+)?)\s?%)?", t, re.I):
        a = f(m.group(2)); lo, hi = (a, f(m.group(3))) if m.group(3) else ("", a) if m.group(1) else (a, a)
        out.append(fact("apr_pct", lo, hi, "pct per year", "", m.group(0).strip(), m.start(), m.end()))
    for m in re.finditer(r"Min\.?\s*(?:₹|Rs\.?)\s?" + NUM + r"\s?(k\b|l\b|lakhs?|crores?|cr\b)?\s*Max\.?\s*(?:₹|Rs\.?)\s?" + NUM + r"\s?(k\b|l\b|lakhs?|crores?|cr\b)?", t, re.I):
        out.append(fact("loan_amount_inr", money(m.group(1), m.group(2)), money(m.group(3), m.group(4)), "INR", "", m.group(0).strip(), m.start(), m.end()))
    for m in re.finditer(r"Min\.?\s*" + NUM + r"\s?%\s*Max\.?\s*" + NUM + r"\s?%", t, re.I):
        if re.search(r"interest|rate", t[max(0, m.start() - 90): m.start()], re.I):
            out.append(fact("interest_rate_pa", f(m.group(1)), f(m.group(2)), "pct per year", "", m.group(0).strip(), m.start(), m.end()))
    for m in re.finditer(r"Min\.?\s*(\d{1,3})\s*months?\s*Max\.?\s*(\d{1,3})\s*months?", t, re.I):
        out.append(fact("tenure_months", float(m.group(1)), float(m.group(2)), "months", "", m.group(0), m.start(), m.end()))
    # --- write-offs
    for m in re.finditer(r"(?:wrote off|write[- ]?offs?|written[- ]off)[^.%]{0,80}?" + MONEY, t, re.I):
        v = money(m.group(1), m.group(2)) / 1e7
        if m.group(2) and m.group(2).lower().startswith(("crore", "cr", "lakh", "lac")):
            out.append(fact("write_off_inr_crore", v, v, "INR crore", "", m.group(0).strip(), m.start(), m.end()))
    seen, uniq = set(), []
    for x in out:
        k = (x["metric"], x["low"], x["high"], x["period"])
        if k not in seen:
            seen.add(k); uniq.append(x)
    return uniq

def gross_revenue(rate_pa, fee_pct, months=12):
    r = rate_pa / 1200
    emi = r * (1 + r) ** months / ((1 + r) ** months - 1)
    return (months * emi - 1 + fee_pct / 100) * 100

def computed_facts(facts):
    rate = [x for x in facts if x["metric"] == "interest_rate_pa" and x["low"] != "" and x["high"] != ""]
    fee = [x for x in facts if x["metric"] == "processing_fee_pct" and x["high"] != ""]
    if not (rate and fee):
        return []
    lo_r, hi_r = min(x["low"] for x in rate), max(x["high"] for x in rate)
    lo_f, hi_f = min(x["low"] if x["low"] != "" else x["high"] for x in fee), max(x["high"] for x in fee)
    lo, hi = gross_revenue(lo_r, lo_f), gross_revenue(hi_r, hi_f)
    return [fact("gross_revenue_pct_of_loan_computed", round(lo, 1), round(hi, 1), "pct of principal (12-month loan, reducing balance)", "",
                 f"computed from rate {lo_r}-{hi_r}% and fee {lo_f}-{hi_f}%", 0, 0)]

FIXTURES = [  # (name, sentence, expected facts as (metric, low, high, period), forbidden facts as (metric, low))
    ("period before an earlier percentage is not borrowed", "Margin fell to 20.85% in FY25 and 19.58% in FY24, even as the average cost of borrowing improved to 10.63%.", [("cost_of_borrowing_pct", 10.63, 10.63, "")], []),
    ("cost of borrowing single value", "During the nine months ended December 2025, NFL raised ~Rs 5,216 crore at average cost of borrowing of ~10.4%.", [("cost_of_borrowing_pct", 10.4, 10.4, None)], []),
    ("cost of borrowing three years", "The average cost of borrowing improved to 10.63% from 11.71% and 12.39% over the same two years.", [("cost_of_borrowing_pct", 10.63, 10.63, None), ("cost_of_borrowing_pct", 11.71, 11.71, None)], []),
    ("borrowing cost in rupees is not a rate", "Therefore, the total borrowing cost of your personal loan will be Rs 1,52,317 and its APR will be 11.16%.", [("apr_pct", 11.16, 11.16, None)], [("cost_of_borrowing_pct", 11.16)]),
    ("credit cost with two periods", "Credit costs have moderated to 4.09% in FY25 and 2.28% in H1FY26.", [("credit_cost_pct", 4.09, 4.09, "FY25"), ("credit_cost_pct", 2.28, 2.28, "H1FY26")], []),
    ("credit cost with three periods", "Credit cost improved to 2.3% (annualised) in the nine months ended December 2025 compared to 4.5% in fiscal 2025 and 5.2% in fiscals 2024.",
     [("credit_cost_pct", 2.3, 2.3, "nine months ended December 2025"), ("credit_cost_pct", 4.5, 4.5, "fiscal 2025"), ("credit_cost_pct", 5.2, 5.2, "fiscals 2024")], []),
    ("90+ dpd with date before", "As on March 31, 2023, 90+dpd for the digital personal loan book stood at 1.46%, for microfinance portfolio - 90+ dpd was 0.34%.",
     [("delinquency_90dpd_pct", 1.46, 1.46, "As on March 31, 2023"), ("delinquency_90dpd_pct", 0.34, 0.34, None)], []),
    ("gross NPA and PCR not mixed", "Gross NPA stood at 2.9% while the provision coverage ratio was 91.48%.", [("gross_npa_pct", 2.9, 2.9, None), ("provision_coverage_pct", 91.48, 91.48, None)], [("gross_npa_pct", 91.48)]),
    ("period does not leak into the next sentence", "Credit costs were 4.09% in FY25. Gross NPA stood at 2.9%.", [("credit_cost_pct", 4.09, 4.09, "FY25"), ("gross_npa_pct", 2.9, 2.9, "")], []),
    ("calculator layout", "Loan Amount Min ₹5,000 Max ₹6,000,000 Rate of Interest Min 6% Max 36% Loan Tenure 5 months Min 3 months Max 72 months",
     [("loan_amount_inr", 5000.0, 6000000.0, None), ("interest_rate_pa", 6.0, 36.0, None), ("tenure_months", 3.0, 72.0, None)], []),
    ("calculator layout with K and L", "Loan Amount Amount ₹ Min ₹ 5K Max ₹ 60L Rate", [("loan_amount_inr", 5000.0, 6000000.0, None)], []),
    ("fee with incl. GST", "Processing Fees (incl. GST): 2.5% [₹1,250 + ₹225 GST]", [("processing_fee_pct", 2.5, 2.5, None)], []),
    ("APR is not an interest rate", "Interest rates - 12% to 27.5% p.a. - Tenures - 6 to 60 months - APR range - up to 49.99%",
     [("interest_rate_pa", 12.0, 27.5, None), ("apr_pct", "", 49.99, None)], [("interest_rate_pa", 49.99)]),
    ("APR range", "APR: 17%-45%* - 100% paperless process", [("apr_pct", 17.0, 45.0, None)], [("interest_rate_pa", 17.0)]),
    ("vintage delinquency", "Vintage delinquency, which is a measure of slippage, remains relatively high in personal loans at 8.2 per cent.", [("vintage_delinquency_pct", 8.2, 8.2, None)], []),
    ("implausible credit cost dropped", "Credit cost of 74% of customers is not a real figure.", [], []),
    ("write-off in crore", "It wrote off INR 438 Cr of financial assets in the last fiscal.", [("write_off_inr_crore", 438.0, 438.0, None)], []),
    ("interest range with p.a.", "Interest rates range from 12% p.a. to 28.5% p.a. depending on profile.", [("interest_rate_pa", 12.0, 28.5, None)], []),
    ("interest range without p.a.", "The interest rate is 9.9% to 45% for eligible customers.", [("interest_rate_pa", 9.9, 45.0, None)], [("interest_rate_pa", 9.9, "single")]),
    ("interest starting at", "Interest rate starting at 14% per annum.", [("interest_rate_pa", 14.0, "", None)], []),
    ("fee up to", "Processing fee up to 5.5% of the loan amount plus GST.", [("processing_fee_pct", "", 5.5, None)], []),
    ("fee of", "A processing fee of 2.5% applies.", [("processing_fee_pct", 2.5, 2.5, None)], []),
    ("fixed fee in rupees", "Processing fee: Rs 7,500 per loan.", [("processing_fee_inr", "", 7500.0, None)], []),
    ("loan range and tenure", "Get personal loans from ₹6,000 to ₹10,00,000 for 6 to 60 months.", [("loan_amount_inr", 6000.0, 1000000.0, None), ("tenure_months", 6.0, 60.0, None)], []),
    ("no facts in plain text", "Please call our customer care for any query about the process.", [], [("credit_cost_pct", ""), ("interest_rate_pa", "")]),
]

def selftest():
    bad = 0
    for name, text, expected, forbidden in FIXTURES:
        got = extract_text(text)
        ok = True
        for metric, lo, hi, per in expected:
            ok &= any(x["metric"] == metric and x["low"] == lo and x["high"] == hi and (per is None or x["period"] == per) for x in got)
        for metric, lo, *rest in forbidden:
            ok &= not any(x["metric"] == metric and (lo == "" or x["low"] == lo or x["high"] == lo) and not (rest and x["low"] != x["high"]) for x in got)
        if not expected:
            ok &= not got
        print(("PASS" if ok else "FAIL"), " ", name); bad += (not ok)
    g = gross_revenue(20, 2.5)
    print(("PASS" if abs(g - 13.7) < 0.1 else "FAIL"), f"  gross revenue formula: 12-month loan, 20% a year, 2.5% fee gives {g:.1f}% (hand calculation 13.7%)"); bad += abs(g - 13.7) >= 0.1
    print(f"\n{len(FIXTURES) + 1 - bad} of {len(FIXTURES) + 1} self-tests passed"); return bad == 0

def read_rows(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []

FAMILY = {"interest_rate_pa": "interest_rate_pa", "processing_fee_pct": "processing_fee_pct", "processing_fee_inr": "processing_fee_inr",
          "loan_amount_inr": "loan_amount_inr", "tenure_months": "tenure_months", "apr_max": "apr_pct"}
RBI_FAMILY = [(r"gross npa|gnpa", "gross_npa_pct"), (r"vintage delinquency", "vintage_delinquency_pct"), (r"credit cost", "credit_cost_pct"),
              (r"net npa", "net_npa_pct"), (r"provision(?:ing)? coverage", "provision_coverage_pct")]

def evaluate(facts, log):
    by_url = {r["url"]: r for r in log}
    gold = []
    for r in read_rows(HERE / "lender_benchmark.csv"):
        if r["source_type"] != "derived":
            gold.append((r["lender"], r["metric"], FAMILY.get(r["metric"]), r["source_url"], [x for x in (r["low"], r["high"]) if x != ""]))
    for r in read_rows(HERE / "rbi_evidence.csv"):
        try: vals = [str(float(r["value"]))]
        except ValueError: continue
        fam = next((fm for pat, fm in RBI_FAMILY if re.search(pat, r["metric"], re.I)), None)
        gold.append(("RBI / market", r["metric"], fam, r["source_url"], vals))
    rows, c = [], {"hit": 0, "miss": 0, "no_rule_for_metric": 0, "page_not_readable": 0, "source_not_fetched": 0}
    for lender, metric, fam, url, vals in gold:
        src = by_url.get(url)
        if fam is None: status = "no_rule_for_metric"
        elif not src: status = "source_not_fetched"
        elif int(src["chars"] or 0) < 2000: status = "page_not_readable"
        else:
            nums = [v for x in facts if x["source_id"] == src["source_id"] and x["metric"] == fam for v in (x["value_low"], x["value_high"]) if v != ""]
            status = "hit" if all(any(abs(float(n) - float(v)) <= 0.05 for n in nums) for v in vals) else "miss"
        c[status] += 1; rows.append({"lender": lender, "hand_labelled_metric": metric, "hand_values": " | ".join(vals), "source_url": url, "result": status})
    with open(HERE / "extraction_eval.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["lender", "hand_labelled_metric", "hand_values", "source_url", "result"]); w.writeheader(); w.writerows(rows)
    scored = c["hit"] + c["miss"]
    print(f"\nCompared with {len(gold)} hand-labelled facts: {c['hit']} found by the extractor, {c['miss']} missed, {c['page_not_readable']} on pages with almost no text, "
          f"{c['no_rule_for_metric']} with no rule written for that metric, {c['source_not_fetched']} on sources not fetched.")
    if scored: print(f"Hit rate where a rule exists and the page is readable: {c['hit'] / scored:.0%} ({c['hit']} of {scored}). Details: market/extraction_eval.csv")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    log = read_rows(HERE / "fetch_log.csv")
    if not log:
        sys.exit("market/fetch_log.csv not found: run python market/fetch_sources.py first.")
    now, facts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), []
    for s in log:
        p = SNAP / f"{s['source_id']}.txt"
        if not p.exists():
            continue
        t = p.read_text(encoding="utf-8"); got = extract_text(t); got += computed_facts(got); n = 0
        for x in got:
            n += 1
            if x["metric"].endswith("_computed"):
                snippet = x["value_text"]
            else:
                st = max(max(0, x["s"] - 60), x["e"] - 210); snippet = t[st: x["e"] + 80]
            facts.append({"fact_id": f"{s['source_id']}-{n}", "source_id": s["source_id"], "lender": s["lender"], "metric": x["metric"], "value_low": x["low"], "value_high": x["high"],
                          "unit": x["unit"], "period": x["period"], "value_text": x["value_text"], "snippet": snippet, "extractor": "computed" if x["metric"].endswith("_computed") else "rule",
                          "extracted_at": now, "review_status": "auto_extracted"})
        print(f"{s['lender']:<12} {len(got):>3} facts   {s['url'][:80]}")
    cols = ["fact_id", "source_id", "lender", "metric", "value_low", "value_high", "unit", "period", "value_text", "snippet", "extractor", "extracted_at", "review_status"]
    with open(HERE / "extracted_facts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(facts)
    print(f"\nExtracted {len(facts)} facts from {len(log)} sources into market/extracted_facts.csv")
    evaluate(facts, log)

if __name__ == "__main__":
    main()
