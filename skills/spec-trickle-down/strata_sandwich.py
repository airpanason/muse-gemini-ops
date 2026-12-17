#!/usr/bin/env python3
"""
strata_sandwich.py
------------------
Executable prototype for the strata (local Qwen / IQ3) pre/post safety sandwich:
  1. Pre-stage sanitizer: proper-noun -> role replacement + amount/contact/ID masking
     using an external config file (kept out of public repositories).
  2. Post-stage mechanical checker:
     - Contamination scan (real names, emails, phones, amounts, sensitive patterns)
     - Allowlist check (IDs, versions, section numbers, dates in output must exist in
       the exact input file passed to the model; skipped with explicit record if omitted)
     - U+FFFD (replacement character) detection
     - Role x forbidden-authority co-occurrence detection
     - Definition-guard mismatch detection (e.g., GEN-13 misdefinition)
     - Diff-table 3rd-column fixed-category validation (scoped strictly to tables
       under a diff-table heading so revision-history tables are not false-flagged)

Provisional decisions (per gem-request_strata-sandwich-prototype_2026-12-17.md):
  - I01 (Config location): External local JSON `strata_sanitizer_config.local.json`
    (excluded from public repos via .gitignore; only `.example.json` is committed).
  - I02 (Retry limit & fallback): Max 2 retries at temperature=0; if U+FFFD or
    mechanical A-item violation persists after 2 retries, fall back to Muse review.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Default provisional I02 constants
PROVISIONAL_RETRY_LIMIT = 2
PROVISIONAL_FALLBACK_TARGET = "Muse_review_fallback"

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
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-\s]?)?(?:\(?\d{2,4}\)?[-\s]?\d{2,4}[-\s]?\d{3,4})")
AMOUNT_RE = re.compile(
    r"(?:[¥￥$]\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:円|万円|億円|ドル|USD|JPY))"
)
# Structured IDs, versions, section numbers, dates for Allowlist check
DOC_ID_RE = re.compile(r"\b(?:OPS-SPEC|REG-AI|GEN|PLAN-MIG|RFI)-[A-Z0-9-]+\b|\bGEN-\d+\b")
VERSION_RE = re.compile(r"\bv\d+\.\d+(?:\.\d+)?\b")
DATE_RE = re.compile(r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")
SECTION_RE = re.compile(r"§\s?\d+(?:\.\d+)*")
HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")


@dataclass
class CheckFinding:
    code: str
    severity: str  # "A" (blocker) or "B" (warning)
    message: str
    evidence: str = ""


@dataclass
class CheckResult:
    passed: bool
    findings: List[CheckFinding] = field(default_factory=list)
    skipped_checks: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    retry_recommended: bool = False
    fallback_target: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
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
    Returns (sanitized_text, applied_replacements_log).
    """
    applied: List[str] = []
    out = text

    # 1. Proper noun -> role replacement (sort longest-first to avoid partial collisions)
    role_map: Dict[str, str] = config.get("proper_noun_to_role", {})
    for src in sorted(role_map.keys(), key=len, reverse=True):
        if src and src in out:
            role = role_map[src]
            out = out.replace(src, role)
            applied.append(f"role_replace:{src}->{role}")

    # 2. Email masking
    if EMAIL_RE.search(out):
        out = EMAIL_RE.sub("[EMAIL]", out)
        applied.append("mask:EMAIL")

    # 3. Amount masking
    if AMOUNT_RE.search(out):
        out = AMOUNT_RE.sub("[AMOUNT]", out)
        applied.append("mask:AMOUNT")

    # 4. Configured sensitive IDs / paths / phones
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


def check_output(
    input_text: Optional[str],
    output_text: str,
    config: Dict[str, Any],
    retry_count: int = 0,
) -> CheckResult:
    """
    Post-stage mechanical checker covering:
      - U+FFFD detection
      - Contamination scan (proper nouns, emails, amounts, forbidden terms)
      - Allowlist verification against input_text (+ global_allowlist in config);
        if input_text is None, Allowlist is skipped and recorded in skipped_checks.
      - Role x forbidden-authority co-occurrence
      - Definition guard (e.g., GEN-13 paired with wrong definition keywords)
      - Diff-table 3rd column fixed-category validation (ONLY under diff-table headings)
    """
    findings: List[CheckFinding] = []
    skipped_checks: List[str] = []
    notes: List[str] = []

    # 1. U+FFFD replacement character check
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

    # 2. Contamination scan: proper nouns from config must not remain in output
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
                message="金額表記が出力へ混入しています（プレースホルダ化漏れ）。",
                evidence=m,
            )
        )

    # 3. Allowlist check: IDs, versions, dates, sections in output must exist in input or global_allowlist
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

        for category, code in (
            ("doc_ids", "POST-ALLOW-ID"),
            ("versions", "POST-ALLOW-VER"),
            ("dates", "POST-ALLOW-DATE"),
            ("sections", "POST-ALLOW-SEC"),
        ):
            allowed = in_tokens[category] | set(global_allow.get(category, []))
            unknown = sorted(out_tokens[category] - allowed)
            for tok in unknown:
                findings.append(
                    CheckFinding(
                        code=code,
                        severity="A",
                        message=f"入力に存在しない {category} が作話・出力されています。",
                        evidence=tok,
                    )
                )

    # 4. Role x forbidden-authority co-occurrence check (line/sentence level)
    segments = _split_sentences_or_lines(output_text)
    for rule in config.get("forbidden_cooccurrences", []):
        role_kw = rule.get("role", "")
        forbidden_kws: Sequence[str] = rule.get("forbidden_keywords", [])
        rule_id = rule.get("id", "POST-COOCCUR")
        for seg in segments:
            if role_kw and role_kw in seg:
                for fkw in forbidden_kws:
                    if fkw and fkw in seg:
                        findings.append(
                            CheckFinding(
                                code=rule_id,
                                severity="A",
                                message=f"役割「{role_kw}」と禁止権限/表現「{fkw}」が同一文内に共起しています（役割逆転の疑い）。",
                                evidence=seg[:120],
                            )
                        )

    # 5. Definition guard (e.g., GEN-13 must not be paired with forbidden misdefinition keywords)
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

    # 6. Diff-table 3rd column fixed-category check (ONLY under diff-table headings)
    allowed_cats = set(config.get("allowed_diff_categories", ALLOWED_DIFF_CATEGORIES))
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
        # Skip header and separator rows
        if col1 in ("節・項目", "対象", "項目") or col3 in ("除外した情報種別", "種別") or set(col1) <= set("-: "):
            continue
        # Multiple categories separated by / or 、 are allowed if every token is in allowed_cats
        cat_tokens = [t.strip() for t in re.split(r"[/、,]", col3) if t.strip()]
        if not cat_tokens or any(t not in allowed_cats for t in cat_tokens):
            findings.append(
                CheckFinding(
                    code="POST-DIFF-CAT",
                    severity="A",
                    message="差分表3列目が固定カテゴリ（固有名詞/金額・料金/個人予定・時刻/連絡先・ID/内部パス）以外の自由記述になっています。",
                    evidence=stripped[:120],
                )
            )

    has_blocker = any(f.severity == "A" for f in findings)
    if not has_blocker:
        return CheckResult(
            passed=True,
            findings=findings,
            skipped_checks=skipped_checks,
            notes=notes,
        )

    # Provisional I02 retry / fallback logic
    if retry_count < PROVISIONAL_RETRY_LIMIT:
        return CheckResult(
            passed=False,
            findings=findings,
            skipped_checks=skipped_checks,
            notes=notes,
            retry_recommended=True,
            fallback_target=None,
        )
    return CheckResult(
        passed=False,
        findings=findings,
        skipped_checks=skipped_checks,
        notes=notes,
        retry_recommended=False,
        fallback_target=PROVISIONAL_FALLBACK_TARGET,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="strata pre/post safety sandwich prototype")
    parser.add_argument("--config", type=Path, required=True, help="Path to sanitizer config JSON")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_san = sub.add_parser("sanitize", help="Run pre-stage sanitizer on input text file")
    p_san.add_argument("--input", type=Path, required=True, help="Raw input file to sanitize (save sanitized output for post-check)")

    p_chk = sub.add_parser("check", help="Run post-stage mechanical checker")
    p_chk.add_argument(
        "--input",
        type=Path,
        required=False,
        default=None,
        help="Exact input file passed to the model (required for Allowlist check; omitted skips Allowlist with explicit note)",
    )
    p_chk.add_argument("--output", type=Path, required=True, help="Model output file to inspect")
    p_chk.add_argument("--retry-count", type=int, default=0)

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
        res = check_output(in_text, out_text, config, retry_count=args.retry_count)
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return 0 if res.passed else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
