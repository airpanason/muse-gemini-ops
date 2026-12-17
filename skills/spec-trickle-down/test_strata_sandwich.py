#!/usr/bin/env python3
"""
test_strata_sandwich.py
-----------------------
Regression test suite for the 5 strata (local Qwen / IQ3) output incidents,
clean output case, revision-history table non-false-positive case, and
Allowlist skip behavior when --input is omitted.
Run with: python3 test_strata_sandwich.py -v
"""

import json
import unittest
from pathlib import Path

from strata_sandwich import check_output, sanitize_input


CONFIG_PATH = Path(__file__).parent / "strata_sanitizer_config.example.json"


class TestStrataSandwichRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cls.base_input = (
            "文書ID: OPS-SPEC-001 v2.0（確定日: 2026-12-16）。\n"
            "対象節: §1, §2, §8.7。\n"
            "原則 GEN-13 は「非公開領域・個人情報の混入防止原則」を指す。\n"
            "役割分担: 主系エージェントが運用統括・最終判断連携を担当し、"
            "副系エージェントは下書き補助・検証支援を担当する。\n"
        )

    def test_pre_sanitizer_masks_proper_nouns_amounts_emails(self) -> None:
        raw = (
            "山田太郎がサンプル株式会社と契約し、Geminiが主導しClaudeとMuseが補助した。"
            "予算は ¥12,800、連絡先は test.user@example.com、電話は 03-1234-5678、"
            "作業先は /working_dir/c_abc123/out です。"
        )
        sanitized, applied = sanitize_input(raw, self.config)
        self.assertNotIn("山田太郎", sanitized)
        self.assertNotIn("サンプル株式会社", sanitized)
        self.assertNotIn("Gemini", sanitized)
        self.assertNotIn("Claude", sanitized)
        self.assertNotIn("Muse", sanitized)
        self.assertNotIn("12,800", sanitized)
        self.assertNotIn("test.user@example.com", sanitized)
        self.assertNotIn("03-1234-5678", sanitized)
        self.assertNotIn("/working_dir/c_abc123/out", sanitized)
        self.assertIn("主系エージェント", sanitized)
        self.assertIn("副系エージェント", sanitized)
        self.assertIn("{{ROLE_USER}}", sanitized)
        self.assertIn("[AMOUNT]", sanitized)
        self.assertIn("[EMAIL]", sanitized)
        self.assertIn("[PHONE]", sanitized)
        self.assertIn("[INTERNAL_PATH]", sanitized)
        self.assertGreaterEqual(len(applied), 7)

    def test_incident_1_fabricated_revision_history(self) -> None:
        """事故1: 改訂履歴の作話（入力にない v1.19〜v1.23 や日付を捏造）"""
        bad_output = (
            "OPS-SPEC-001 v2.0 の改訂履歴:\n"
            "- v1.19 (2026-11-01): 初期ドラフト作成\n"
            "- v1.23 (2026-12-01): 公開ゲート追記\n"
        )
        res = check_output(self.base_input, bad_output, self.config)
        self.assertFalse(res.passed)
        codes = {f.code for f in res.findings}
        self.assertIn("POST-ALLOW-VER", codes)
        self.assertIn("POST-ALLOW-DATE", codes)

    def test_incident_2_gen13_misdefinition(self) -> None:
        """事故2: 原則IDの誤定義（GEN-13 を「自動公開ゲート」と誤定義）"""
        bad_output = (
            "OPS-SPEC-001 v2.0 の §8.7 において、GEN-13 は自動公開ゲートの承認基準として定義されている。\n"
        )
        res = check_output(self.base_input, bad_output, self.config)
        self.assertFalse(res.passed)
        codes = {f.code for f in res.findings}
        self.assertIn("POST-DEF-GUARD", codes)

    def test_incident_3_role_reversal(self) -> None:
        """事故3: 役割の逆転（副系エージェントが正本確定・最終承認、または主系が補助のみと誤記）"""
        bad_output = (
            "OPS-SPEC-001 v2.0 では、副系エージェントが正本確定および最終承認を行う。\n"
        )
        res = check_output(self.base_input, bad_output, self.config)
        self.assertFalse(res.passed)
        codes = {f.code for f in res.findings}
        self.assertIn("POST-COOCCUR-SUB-AUTH", codes)

    def test_incident_4_diff_table_leakage(self) -> None:
        """事故4: 差分表見出し配下での金額・固有名・メール漏洩および自由記述違反"""
        bad_output = (
            "## 差分表\n"
            "| 節・項目 | 公開版での変更概要 | 除外した情報種別 |\n"
            "| --- | --- | --- |\n"
            "| §2 | 予算記述を一般化 | 山田太郎の月額 ¥15,000 と user@example.com を削除 |\n"
        )
        res = check_output(self.base_input, bad_output, self.config)
        self.assertFalse(res.passed)
        codes = {f.code for f in res.findings}
        self.assertIn("POST-CONTAM-NAME", codes)
        self.assertIn("POST-CONTAM-AMOUNT", codes)
        self.assertIn("POST-CONTAM-EMAIL", codes)
        self.assertIn("POST-DIFF-CAT", codes)

    def test_incident_5_ufffd_mojibake(self) -> None:
        """事故5: 文字化け（置換文字 U+FFFD の混入）とリトライ上限時のフォールバック判定"""
        bad_output = "OPS-SPEC-001 v2.0 の確認結\ufffdは正常です。\n"
        res_first = check_output(self.base_input, bad_output, self.config, retry_count=0)
        self.assertFalse(res_first.passed)
        self.assertTrue(res_first.retry_recommended)
        self.assertIsNone(res_first.fallback_target)
        self.assertIn("POST-UFFFD-01", {f.code for f in res_first.findings})

        res_exhausted = check_output(self.base_input, bad_output, self.config, retry_count=2)
        self.assertFalse(res_exhausted.passed)
        self.assertFalse(res_exhausted.retry_recommended)
        self.assertEqual(res_exhausted.fallback_target, "Muse_review_fallback")

    def test_clean_output_passes_without_false_positive(self) -> None:
        """正常出力1件が誤検知で落ちないことを確認"""
        good_output = (
            "OPS-SPEC-001 v2.0（2026-12-16）の §1・§2 について、"
            "主系エージェントが運用統括を担当し、副系エージェントが下書き補助・検証支援を担当します。\n"
            "GEN-13 は非公開領域・個人情報の混入防止原則です。\n\n"
            "## 差分表\n"
            "| 節・項目 | 公開版での変更概要 | 除外した情報種別 |\n"
            "| --- | --- | --- |\n"
            "| §1 | 担当者表記を役割名へ統一 | 固有名詞 |\n"
            "| §2 | 費用例をプレースホルダ化 | 金額・料金 / 連絡先・ID |\n"
        )
        res = check_output(self.base_input, good_output, self.config)
        self.assertTrue(res.passed, f"Unexpected findings: {res.findings}")
        self.assertEqual(len(res.findings), 0)

    def test_revision_history_table_not_false_flagged_as_diff_table(self) -> None:
        """修正(2): 改訂履歴の3列テーブルが差分表カテゴリ検査に誤検知されないこと"""
        output_with_rev_table = (
            "## 改訂履歴\n"
            "| 版 | 日付 | 変更内容 |\n"
            "| --- | --- | --- |\n"
            "| v2.0 | 2026-12-16 | 正本確定・反映 |\n\n"
            "## 公開版差分表\n"
            "| 節・項目 | 公開版での変更概要 | 除外した情報種別 |\n"
            "| --- | --- | --- |\n"
            "| §1 | 役割名へ統一 | 固有名詞 |\n"
        )
        res = check_output(self.base_input, output_with_rev_table, self.config)
        self.assertTrue(res.passed, f"Unexpected findings: {res.findings}")
        self.assertNotIn("POST-DIFF-CAT", {f.code for f in res.findings})

    def test_allowlist_skipped_when_input_omitted(self) -> None:
        """修正(3): 入力ファイル未指定時にAllowlist照合をスキップし結果へ明記すること"""
        output_with_unlisted_ver = (
            "OPS-SPEC-001 v9.9（2099-01-01）の記載テスト。\n"
        )
        res = check_output(None, output_with_unlisted_ver, self.config)
        self.assertTrue(res.passed, f"Unexpected findings: {res.findings}")
        self.assertIn("allowlist", res.skipped_checks)
        self.assertTrue(any("スキップ" in n for n in res.notes))


if __name__ == "__main__":
    unittest.main()
