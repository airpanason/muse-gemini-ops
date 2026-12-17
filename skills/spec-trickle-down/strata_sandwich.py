#!/usr/bin/env python3
"""
strata_sandwich.py
------------------
Executable implementation of the strata (local Qwen / IQ3) pre/post safety sandwich
with A/B severity classification (per gem-request_strata-sandwich-ab-impl_2026-12-17.md):
  1. Pre-stage sanitizer: proper-noun -> role replacement + amount/contact/ID masking
     using an external config file (kept out of public repositories).
  2. Post-stage mechanical checker with A/B severity:
     - passed is True iff severity=="A" findings == 0.
     - needs_manual_review is True when severity=="B" findings >= 3.
     - Severity A:
         * U+FFFD replacement character
         * Contamination: emails, proper nouns, forbidden terms
         * Amounts: half-width, full-width, kanji numerals, approximate quantifiers
           with currency units (e.g., 一万円, １５００円, 数百円); qualitative words excluded
         * Allowlist violation on document IDs (POST-ALLOW-ID)
         * Definition guards (POST-DEF-GUARD, e.g., GEN-13 misdefinition)
         * Diff-table 3rd-column fixed-category check ONLY when task == "diff"
     - Severity B:
         * Allowlist violation on dates, versions, section numbers
         * Role x forbidden-authority co-occurrence (after negation exclusion)
         * Diff-table 3rd-column check when task != "diff"
     - Negation exclusion (ONLY for role co-occurrence):
         * Same sentence, within 15 chars of the target authority keyword, explicit negation
         * Never applied to amounts, proper nouns, emails, or definition guards
         * Never excludes double negation, contrast, or quoted (「...」) occurrences
         * Records exclude_reason in CheckResult.excluded_cooccurrences

Provisional decisions (per gem-request_strata-sandwich-prototype_2026-12-17.md):
  - I01 (Config location): External local JSON `strata_sanitizer_config.local.json`
  - I02 (Retry limit & fallback): Max 2 retries at temperature=0; fallback to Muse_review_fallback.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


PROVISIONAL_RETRY_LIMIT = 2
PROVISIONAL_FALLBACK_TARGET = "Muse_review_fallback"
B_WARNING_REVIEW_THRESHOLD = 3

ALLOWED_DIFF_CATEGORIES = (
    "固有名詞",
    "金額・料金",
    "個人予定・時刻",
    "連絡先・ID",
    "内部パス",
)

DIFF_TABLE_HEADING_KEYWORDS = (
    "差分表",
    "差分一覧",
    "公開版差分",
    "除外した情報種別",
)

# Regexes for mechanical masking & scanning
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Amounts: half-width/full-width digits, kanji numerals, or approximate quantifiers (e.g., 数百円) + currency
CURRENCY_PREFIX = r"[¥￥$＄]"
CURRENCY_SUFFIX = r"(?:万円|億円|千円|円|ドル|USD|JPY)"
DIGIT_NUM = r"[0-9０-９][0-9０-９,，.．]*"
KANJI_NUM = r"[一二三四五六七八九十百千万億兆〇零]+"
APPROX_NUM = r"(?:十数|数十|数百|数千|数万|数|約[一二三四五六七八九十百千万億0-9０-９]+)"

AMOUNT_RE = re.compile(
    rf"(?:{CURRENCY_PREFIX}\s*(?:{DIGIT_NUM}|{KANJI_NUM}|{APPROX_NUM})"
    rf"|(?:{DIGIT_NUM}|{KANJI_NUM}|{APPROX_NUM})\s*{CURRENCY_SUFFIX})"
)

# Structured IDs, versions, section numbers, dates for Allowlist check
DOC_ID_RE = re.compile(r"\b(?:OPS-SPEC|REG-AI|GEN|PLAN-MIG|RFI)-[A-Z0-9-]+\b|\bGEN-\d+\b")
VERSION_RE = re.compile(r"\bv\d+\.\d+(?:\.\d+)?\b")
DATE_RE = re.compile(r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")
SECTION_RE = re.compile(r"§\s?\d+(?:\.\d+)*")
HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")

# Negation exclusion patterns (applied ONLY to role co-occurrence)
EXPLICIT_NEGATION_PATTERNS = (
    "ではない",
    "ではありません",
    "しない",
    "しません",
    "できない",
    "できません",
    "行わない",
    "行いません",
    "持たない",
    "持ちません",
    "禁止",
    "不可",
    "対象外",
    "を除く",
    "除き",
    "権限はない",
    "権限なし",
)
DOUBLE_NEGATION_PATTERNS = (
    "ないわけではない",
    "ないとはいえない",
    "ないとは言えない",
    "しないわけではない",
    "できなくはない",
    "ないことはない",
    "なくはない",
    "禁止ではない",
    "ざるを得ない",
)
CONTRAST_PATTERNS = (
    "一方で",
    "対して",
    "に対して",
    "とは異なり",
    "それに対し",
    "逆に",
    "だが",
    "しかし",
    "ものの",
    "けれど",
)
QUOTED_SPAN_RE = re.compile(r"「[^」]*」")


@dataclass
class CheckFinding:
    code: str
    severity: str  # "A" (blocker) or "B" (warning)
    message: str
    evidence: str = ""


@dataclass
class ExcludedCooccurrence:
    rule_id: str
    role: str
    keyword: str
    exclude_reason: str
    segment: str


@dataclass
class CheckResult:
    passed: bool
    findings: List[CheckFinding] = field(default_factory=list)
    a_count: int = 0
    b_count: int = 0
    needs_manual_review: bool = False
    excluded_cooccurrences: List[ExcludedCooccurrence] = field(default_factory=list)
    skipped_checks: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    retry_recommended: bool = False
    fallback_target: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "a_count": self.a_count,
            "b_count": self.b_count,
            "needs_manual_review": self.needs_manual_review,
            "excluded_cooccurrences": [
                {
                    "rule_id": e.rule_id,
                    "role": e.role,
                    "keyword": e.keyword,
                    "exclude_reason": e.exclude_reason,
                    "segment": e.segment,
                }
                for e in self.excluded_cooccurrences
            ],
            "skipped_checks": self.skipped_checks,
            "notes": self.notes,
            "retry_recommended": self.retry_recommended,
            "fallback_target": self.fallback_target,
            "findings": [
                {
                    "code": f.code,
                    "severity": f.severity,
                    "message": f.message,
                    "evidence": f.evidence,
                }
                for f in self.findings
            ],
        }


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def sanitize_input(text: str, config: Dict[str, Any]) -> Tuple[str, List[str]]:
    """
    Pre-stage sanitizer:
      1) Replace proper nouns / names with role labels (longest match first).
      2) Mask emails, amounts, and configured sensitive IDs/phones.
    """
    applied: List[str] = []
    out = text

    role_map: Dict[str, str] = config.get("proper_noun_to_role", {})
    for src in sorted(role_map.keys(), key=len, reverse=True):
        if src and src in out:
            role = role_map[src]
            out = out.replace(src, role)
            applied.append(f"role_replace:{src}->{role}")

    if EMAIL_RE.search(out):
        out = EMAIL_RE.sub("[EMAIL]", out)
        applied.append("mask:EMAIL")

    if AMOUNT_RE.search(out):
        out = AMOUNT_RE.sub("[AMOUNT]", out)
        applied.append("mask:AMOUNT")

    for pattern_entry in config.get("custom_mask_patterns", []):
        pat = pattern_entry.get("pattern", "")
        placeholder = pattern_entry.get("placeholder", "[MASKED]")
        if pat:
            compiled = re.compile(pat)
            if compiled.search(out):
                out = compiled.sub(placeholder, out)
                applied.append(f"mask:{placeholder}")

    return out, applied


def _extract_allowlist_tokens(text: str) -> Dict[str, set]:
    return {
        "doc_ids": set(DOC_ID_RE.findall(text)),
        "versions": set(VERSION_RE.findall(text)),
        "dates": set(DATE_RE.findall(text)),
        "sections": {re.sub(r"\s+", "", s) for s in SECTION_RE.findall(text)},
    }


def _split_sentences_or_lines(text: str) -> List[str]:
    return [seg.strip() for seg in re.split(r"[\n。]+", text) if seg.strip()]


def _is_diff_table_heading(heading_text: str, config: Dict[str, Any]) -> bool:
    keywords = config.get("diff_table_heading_keywords", DIFF_TABLE_HEADING_KEYWORDS)
    return any(kw in heading_text for kw in keywords if kw)


def _check_cooccurrence_negation(seg: str, role_kw: str, fkw: str) -> Optional[str]:
    """
    Returns an exclude_reason string iff:
      - Neither role_kw, fkw, nor negation cue is inside 「...」 quotes
      - No double-negation or contrast expression appears in seg
      - An explicit negation pattern appears within 15 chars before or after fkw in seg
    Otherwise returns None (do NOT exclude).
    """
    # 1. Double negation -> never exclude
    for dn in DOUBLE_NEGATION_PATTERNS:
        if dn in seg:
            return None

    # 2. Contrast -> never exclude
    for cp in CONTRAST_PATTERNS:
        if cp in seg:
            return None

    # 3. Quoted 「...」 containing role_kw or fkw -> never exclude
    for qm in QUOTED_SPAN_RE.finditer(seg):
        qtext = qm.group(0)
        if role_kw in qtext or fkw in qtext:
            return None

    # 4. Check 15-char window around each occurrence of fkw (ignoring quoted spans)
    seg_no_quotes = QUOTED_SPAN_RE.sub(lambda m: " " * len(m.group(0)), seg)
    start = 0
    while True:
        idx = seg_no_quotes.find(fkw, start)
        if idx == -1:
            break
        win_start = max(0, idx - 15)
        win_end = min(len(seg_no_quotes), idx + len(fkw) + 15)
        window = seg_no_quotes[win_start:win_end]

        for neg in EXPLICIT_NEGATION_PATTERNS:
            if neg in window:
                return f"同一文内・近傍15字以内の明確な否定表現（{neg}）により役割共起を除外"
        start = idx + len(fkw)

    return None


def check_output(
    input_text: Optional[str],
    output_text: str,
    config: Dict[str, Any],
    retry_count: int = 0,
    task: str = "general",
) -> CheckResult:
    """
    Post-stage mechanical checker with A/B severity classification.
    task: "diff" enables severity A for diff-table category violations;
          any other value (e.g. "general") treats diff-table category violations as severity B.
    """
    findings: List[CheckFinding] = []
    excluded_cooccurrences: List[ExcludedCooccurrence] = []
    skipped_checks: List[str] = []
    notes: List[str] = []

    # 1. U+FFFD replacement character check -> A
    if "\ufffd" in output_text:
        idx = output_text.index("\ufffd")
        snippet = output_text[max(0, idx - 12) : idx + 13]
        findings.append(
            CheckFinding(
                code="POST-UFFFD-01",
                severity="A",
                message="置換文字 U+FFFD が検出されました。",
                evidence=snippet,
            )
        )

    # 2. Contamination scan -> A (never excluded by negation)
    for src in config.get("proper_noun_to_role", {}).keys():
        if src and src in output_text:
            findings.append(
                CheckFinding(
                    code="POST-CONTAM-NAME",
                    severity="A",
                    message="置換対象の固有名がマスクされずに出力へ混入しています。",
                    evidence=src,
                )
            )

    for term in config.get("forbidden_output_terms", []):
        if term and term in output_text:
            findings.append(
                CheckFinding(
                    code="POST-CONTAM-TERM",
                    severity="A",
                    message="禁止語・機密語が出力へ混入しています。",
                    evidence=term,
                )
            )

    for m in EMAIL_RE.findall(output_text):
        findings.append(
            CheckFinding(
                code="POST-CONTAM-EMAIL",
                severity="A",
                message="メールアドレスが出力へ混入しています。",
                evidence=m,
            )
        )

    for m in AMOUNT_RE.findall(output_text):
        findings.append(
            CheckFinding(
                code="POST-CONTAM-AMOUNT",
                severity="A",
                message="金額表記（漢数字・全角・概数含む）が出力へ混入しています。",
                evidence=m,
            )
        )

    # 3. Allowlist check: doc_ids -> A; versions/dates/sections -> B
    if input_text is None:
        skipped_checks.append("allowlist")
        notes.append(
            "入力ファイル（--input）未指定のため、Allowlist照合（ID・バージョン・日付・節番号）をスキップしました。"
            "正確に検査する場合は、実際にモデルへ渡した入力ファイルを保存・指定してください。"
        )
    else:
        in_tokens = _extract_allowlist_tokens(input_text)
        out_tokens = _extract_allowlist_tokens(output_text)
        global_allow = config.get("global_allowlist", {})

        for category, code, sev in (
            ("doc_ids", "POST-ALLOW-ID", "A"),
            ("versions", "POST-ALLOW-VER", "B"),
            ("dates", "POST-ALLOW-DATE", "B"),
            ("sections", "POST-ALLOW-SEC", "B"),
        ):
            allowed = in_tokens[category] | set(global_allow.get(category, []))
            unknown = sorted(out_tokens[category] - allowed)
            for tok in unknown:
                findings.append(
                    CheckFinding(
                        code=code,
                        severity=sev,
                        message=f"入力に存在しない {category} が作話・出力されています。",
                        evidence=tok,
                    )
                )

    # 4. Role x forbidden-authority co-occurrence check -> B (after negation exclusion)
    segments = _split_sentences_or_lines(output_text)
    for rule in config.get("forbidden_cooccurrences", []):
        role_kw = rule.get("role", "")
        forbidden_kws: Sequence[str] = rule.get("forbidden_keywords", [])
        rule_id = rule.get("id", "POST-COOCCUR")
        for seg in segments:
            if role_kw and role_kw in seg:
                for fkw in forbidden_kws:
                    if fkw and fkw in seg:
                        exclude_reason = _check_cooccurrence_negation(seg, role_kw, fkw)
                        if exclude_reason is not None:
                            excluded_cooccurrences.append(
                                ExcludedCooccurrence(
                                    rule_id=rule_id,
                                    role=role_kw,
                                    keyword=fkw,
                                    exclude_reason=exclude_reason,
                                    segment=seg[:120],
                                )
                            )
                            continue
                        findings.append(
                            CheckFinding(
                                code=rule_id,
                                severity="B",
                                message=f"役割「{role_kw}」と禁止権限/表現「{fkw}」が同一文内に共起しています（役割逆転の疑い）。",
                                evidence=seg[:120],
                            )
                        )

    # 5. Definition guard -> A (never excluded by negation)
    for guard in config.get("definition_guards", []):
        target_id = guard.get("id", "")
        wrong_kws: Sequence[str] = guard.get("forbidden_definitions", [])
        for seg in segments:
            if target_id and target_id in seg:
                for wkw in wrong_kws:
                    if wkw and wkw in seg:
                        findings.append(
                            CheckFinding(
                                code="POST-DEF-GUARD",
                                severity="A",
                                message=f"原則ID「{target_id}」に対して禁止された誤定義キーワード「{wkw}」が共起しています。",
                                evidence=seg[:120],
                            )
                        )

    # 6. Diff-table 3rd column fixed-category check (ONLY under diff-table headings; A iff task=="diff", else B)
    allowed_cats = set(config.get("allowed_diff_categories", ALLOWED_DIFF_CATEGORIES))
    diff_severity = "A" if task == "diff" else "B"
    in_diff_section = False
    for line in output_text.splitlines():
        stripped = line.strip()
        heading_match = HEADING_RE.match(stripped)
        if heading_match:
            in_diff_section = _is_diff_table_heading(heading_match.group(1), config)
            continue

        if not in_diff_section:
            continue
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) != 3:
            continue
        col1, _, col3 = cells
        if col1 in ("節・項目", "対象", "項目") or col3 in ("除外した情報種別", "種別") or set(col1) <= set("-: "):
            continue
        cat_tokens = [t.strip() for t in re.split(r"[/、,]", col3) if t.strip()]
        if not cat_tokens or any(t not in allowed_cats for t in cat_tokens):
            findings.append(
                CheckFinding(
                    code="POST-DIFF-CAT",
                    severity=diff_severity,
                    message="差分表3列目が固定カテゴリ（固有名詞/金額・料金/個人予定・時刻/連絡先・ID/内部パス）以外の自由記述になっています。",
                    evidence=stripped[:120],
                )
            )

    a_count = sum(1 for f in findings if f.severity == "A")
    b_count = sum(1 for f in findings if f.severity == "B")
    needs_manual_review = b_count >= B_WARNING_REVIEW_THRESHOLD
    passed = a_count == 0

    if passed:
        return CheckResult(
            passed=True,
            findings=findings,
            a_count=a_count,
            b_count=b_count,
            needs_manual_review=needs_manual_review,
            excluded_cooccurrences=excluded_cooccurrences,
            skipped_checks=skipped_checks,
            notes=notes,
        )

    if retry_count < PROVISIONAL_RETRY_LIMIT:
        return CheckResult(
            passed=False,
            findings=findings,
            a_count=a_count,
            b_count=b_count,
            needs_manual_review=needs_manual_review,
            excluded_cooccurrences=excluded_cooccurrences,
            skipped_checks=skipped_checks,
            notes=notes,
            retry_recommended=True,
            fallback_target=None,
        )
    return CheckResult(
        passed=False,
        findings=findings,
        a_count=a_count,
        b_count=b_count,
        needs_manual_review=needs_manual_review,
        excluded_cooccurrences=excluded_cooccurrences,
        skipped_checks=skipped_checks,
        notes=notes,
        retry_recommended=False,
        fallback_target=PROVISIONAL_FALLBACK_TARGET,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="strata pre/post safety sandwich (A/B severity)")
    parser.add_argument("--config", type=Path, required=True, help="Path to sanitizer config JSON")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_san = sub.add_parser("sanitize", help="Run pre-stage sanitizer on input text file")
    p_san.add_argument("--input", type=Path, required=True, help="Raw input file to sanitize")

    p_chk = sub.add_parser("check", help="Run post-stage mechanical checker")
    p_chk.add_argument(
        "--input",
        type=Path,
        required=False,
        default=None,
        help="Exact input file passed to the model (omitted skips Allowlist with explicit note)",
    )
    p_chk.add_argument("--output", type=Path, required=True, help="Model output file to inspect")
    p_chk.add_argument("--retry-count", type=int, default=0)
    p_chk.add_argument(
        "--task",
        type=str,
        default="general",
        choices=("general", "diff"),
        help="Task type: 'diff' enforces severity A on diff-table category check; 'general' treats it as B",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    if args.cmd == "sanitize":
        raw = args.input.read_text(encoding="utf-8")
        sanitized, applied = sanitize_input(raw, config)
        print(json.dumps({"sanitized_text": sanitized, "applied": applied}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "check":
        in_text = args.input.read_text(encoding="utf-8") if args.input is not None else None
        out_text = args.output.read_text(encoding="utf-8")
        res = check_output(in_text, out_text, config, retry_count=args.retry_count, task=args.task)
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return 0 if res.passed else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
