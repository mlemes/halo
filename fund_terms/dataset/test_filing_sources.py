import csv
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import collect_br_topup
import collect_currency_filings
import filing_sources
import select_br_classes


FUND_FIELDS = ("ID_Registro_Fundo", "CNPJ_Fundo", "Tipo_Fundo",
               "Denominacao_Social", "Situacao", "Gestor", "Administrador")
CLASS_FIELDS = ("ID_Registro_Fundo", "ID_Registro_Classe", "CNPJ_Classe",
                "Tipo_Classe", "Denominacao_Social", "Situacao",
                "Data_Registro", "Classificacao", "Indicador_Desempenho")


def _write_registry(path, funds, classes):
    with zipfile.ZipFile(path, "w") as archive:
        for name, fields, rows in (("registro_fundo.csv", FUND_FIELDS, funds),
                                   ("registro_classe.csv", CLASS_FIELDS, classes)):
            text = io.StringIO()
            writer = csv.DictWriter(text, fieldnames=fields, delimiter=";",
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            archive.writestr(name, text.getvalue().encode("latin-1"))


class TestCvmEtfRegistryFamily(unittest.TestCase):
    def test_only_exact_fiim_family_is_etf(self):
        self.assertTrue(filing_sources.is_cvm_etf_registration(
            "Classes de Cotas de Fundos FIIM", "FIIM"))
        # Ordinary FIF equity/index-tracking funds never qualify by name or
        # benchmark, and a mismatched inventend family is not accepted.
        self.assertFalse(filing_sources.is_cvm_etf_registration(
            "Classes de Cotas de Fundos FIF", "FIF"))
        self.assertFalse(filing_sources.is_cvm_etf_registration(
            "Classes de Cotas de Fundos FIF", "FIIM"))
        self.assertFalse(filing_sources.is_cvm_etf_registration(
            "Classes de Cotas de Fundos FIIM", "FI"))
        self.assertFalse(filing_sources.is_cvm_etf_registration(
            "Classes de Cotas de Fundos ETF", "FIIM"))

    def test_build_classes_separates_etf_from_fif_index_trackers(self):
        funds = [
            dict(zip(FUND_FIELDS, ("1", "20000000000101", "FIIM",
                                   "ETF OFICIAL", "Em Funcionamento Normal",
                                   "Gestor ETF", "Admin"))),
            dict(zip(FUND_FIELDS, ("2", "20000000000102", "FIF",
                                   "FIF IBOVESPA", "Em Funcionamento Normal",
                                   "Gestor FIF", "Admin"))),
            dict(zip(FUND_FIELDS, ("3", "20000000000103", "FIIM",
                                   "FIIM COM CLASSE FIF", "Em Funcionamento Normal",
                                   "Gestor Misto", "Admin"))),
            dict(zip(FUND_FIELDS, ("4", "20000000000104", "FIF",
                                   "FIF MAS CLASSE FIIM", "Em Funcionamento Normal",
                                   "Gestor Errado", "Admin"))),
        ]
        classes = [
            dict(zip(CLASS_FIELDS, ("1", "11", "10000000000101",
                                    "Classes de Cotas de Fundos FIIM",
                                    "ISHARES IBOVESPA", "Em Funcionamento Normal",
                                    "2020-01-01", "", "Ibovespa"))),
            dict(zip(CLASS_FIELDS, ("2", "12", "10000000000102",
                                    "Classes de Cotas de Fundos FIF",
                                    "FIF QUE SEGUE O IBOVESPA", "Em Funcionamento Normal",
                                    "2020-01-01", "Ações", "Ibovespa"))),
            dict(zip(CLASS_FIELDS, ("3", "13", "10000000000103",
                                    "Classes de Cotas de Fundos FIF",
                                    "FIF DE FIIM", "Em Funcionamento Normal",
                                    "2020-01-01", "Ações", "Ibovespa"))),
            dict(zip(CLASS_FIELDS, ("4", "14", "10000000000104",
                                    "Classes de Cotas de Fundos FIIM",
                                    "FIIM FALSO", "Em Funcionamento Normal",
                                    "2020-01-01", "", ""))),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "registry.zip"
            _write_registry(path, funds, classes)
            built = collect_br_topup.build_classes(
                path, select_br_classes, collect_currency_filings, filing_sources)

        self.assertEqual(built["10000000000101"].stratum, "ETF")
        self.assertEqual(built["10000000000101"].fund_type, "FIIM")
        self.assertEqual(built["10000000000101"].class_type,
                         "Classes de Cotas de Fundos FIIM")
        self.assertEqual(built["10000000000101"].fund_registration_id, "1")
        self.assertEqual(built["10000000000101"].class_registration_id, "11")
        self.assertEqual(built["10000000000102"].stratum, "Ações")
        self.assertEqual(built["10000000000103"].stratum, "Ações")
        self.assertNotIn("10000000000104", built)  # FIIM class, FIF parent

    def test_target_categories_are_opt_in(self):
        self.assertEqual(collect_br_topup.target_categories(False),
                         collect_br_topup.LEGACY_CATEGORIES)
        self.assertEqual(len(collect_br_topup.target_categories(False)), 7)
        self.assertEqual(collect_br_topup.target_categories(True)[-1], "ETF")
        self.assertEqual(len(collect_br_topup.target_categories(True)), 8)


if __name__ == "__main__":
    unittest.main()
