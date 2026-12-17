import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from score_entry_binance_candle_raw_direction_independent_calendar import archived_contracts_match


class ArchivedContractTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.catalog = Path(folder) / "_symbols.json"
        self.catalog.write_text(json.dumps({
            "ACTIVEUSDT": {"coin": "ACTIVE"},
            "OTHERCODEUSDT": {"coin": "ALIAS"},
        }), encoding="utf-8")
        self.retired = self.catalog.with_name("binance_RETIRED_1h.csv")
        self.retired.write_text("ts_kst,close\n2025-01-01T00:00:00,1\n", encoding="utf-8")

    def check_pair(self, ticker, contract):
        return archived_contracts_match(pd.DataFrame({"ticker": [ticker], "contract": [contract]}), self.catalog)

    def test_a_removed_canonical_contract_with_local_history_is_available(self):
        self.assertTrue(self.check_pair("RETIRED", "RETIREDUSDT"))

    def test_unknown_or_wrong_quote_contract_is_rejected(self):
        self.assertFalse(self.check_pair("UNKNOWN", "UNKNOWNUSDT"))
        self.assertFalse(self.check_pair("RETIRED", "RETIREDUSDC"))
        self.assertFalse(self.check_pair("../RETIRED", "../RETIREDUSDT"))
        self.assertFalse(self.check_pair("RETIRED", "ACTIVEUSDT"))

    def test_current_catalog_identity_takes_precedence_over_archived_file(self):
        self.catalog.with_name("binance_ALIAS_1h.csv").write_text("ts_kst,close\n", encoding="utf-8")
        self.assertTrue(self.check_pair("ALIAS", "OTHERCODEUSDT"))
        self.assertFalse(self.check_pair("ALIAS", "ALIASUSDT"))


if __name__ == "__main__":
    unittest.main()
