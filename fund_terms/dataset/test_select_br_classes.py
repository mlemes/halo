import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from select_br_classes import select_classes


def cnpj(number):
    return f"{number:014d}"


def registry(path, funds, classes):
    tables = [
        ("registro_fundo.csv", ("ID_Registro_Fundo", "CNPJ_Fundo", "Gestor", "Administrador"), funds),
        ("registro_classe.csv", ("ID_Registro_Fundo", "CNPJ_Classe", "Tipo_Classe", "Classificacao", "Forma_Condominio"), classes),
    ]
    with zipfile.ZipFile(path, "w") as archive:
        for filename, headers, rows in tables:
            buf = io.StringIO(newline="")
            writer = csv.writer(buf, delimiter=";")
            writer.writerow(headers)
            writer.writerows(rows)
            archive.writestr(filename, buf.getvalue().encode("latin-1"))
    return path


FIF = "Classes de Cotas de Fundos FIF"


class BrazilianClassSelection(unittest.TestCase):
    def test_seven_groups_and_their_annexes(self):
        strategies = ("Renda Fixa", "Ações", "Multimercado", "Cambial", "FII", "FIDC", "FIP")
        annexes = ("I", "I", "I", "I", "III", "II", "IV")
        funds = [(n, cnpj(n), "Gestão" if n < 7 else "", "Admin") for n in range(1, 8)]
        classes = [(n, cnpj(n + 20), FIF if n <= 4 else "Classes de Cotas de Fundos " + group,
                    group if n <= 4 else "", "Aberto" if n <= 4 else "")
                   for n, group in enumerate(strategies, 1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = registry(Path(tmp) / "reg.zip", funds, classes)
            result = select_classes(path, {r[1] for r in classes})
        self.assertEqual([(r["stratum"], r["annex"]) for r in result], list(zip(strategies, annexes)))
        self.assertEqual(result[0]["cnpj"], cnpj(21))
        self.assertEqual((result[-1]["manager"], result[-1]["structure"]), ("Admin", ""))

    def test_manage_repeats_and_hold_out_pilot_siblings_and_ambiguous_ids(self):
        pilot = "00832435000100"
        funds = [(n, cnpj(n), manager, "") for n, manager in enumerate(["A", "A", "B", "C", "X"], 1)]
        classes = [(n, cnpj(n + 10), FIF, "Ações", "Aberto") for n in range(1, 6)]
        classes += [(1, cnpj(60), FIF, "Ações", "Fechado"),
                    (3, cnpj(70), FIF, "Ações", "Aberto"),
                    (4, cnpj(70), "Other", "", ""),
                    (5, pilot, FIF, "Ações", "Aberto"),
                    (4, cnpj(80), FIF, "Ações", "Aberto")]
        eligible = {r[1] for r in classes} - {cnpj(80)}
        with tempfile.TemporaryDirectory() as tmp:
            first = registry(Path(tmp) / "a.zip", funds, classes)
            reverse = registry(Path(tmp) / "b.zip", reversed(funds), reversed(classes))
            chosen = select_classes(first, eligible)
            self.assertEqual(chosen, select_classes(reverse, sorted(eligible, reverse=True)))
            self.assertEqual({r["manager"] for r in select_classes(first, eligible, 3)}, {"A", "B", "C"})
        self.assertEqual(len(chosen), 4)
        self.assertEqual({r["parent_cnpj"] for r in chosen}, {cnpj(n) for n in range(1, 5)})
        self.assertFalse({r["cnpj"] for r in chosen} & {pilot, cnpj(15), cnpj(70), cnpj(80)})

    def test_funds_with_multiple_registered_managers_are_order_independent(self):
        funds = [("1", cnpj(1), "Zeta", ""), ("1", cnpj(1), "Alpha", "")]
        classes = [("1", cnpj(2), FIF, "Renda Fixa", "Fechado")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            direct = registry(path / "a.zip", funds, classes)
            reverse = registry(path / "b.zip", reversed(funds), classes)
            first = select_classes(direct, {cnpj(2)})
            self.assertEqual(first, select_classes(reverse, {cnpj(2)}))
            self.assertEqual(first[0]["manager"], "Alpha")

    def test_cli_requires_an_exact_official_pdf_or_word_receipt_in_range(self):
        official = "https://web.cvm.gov.br/reg.DOCX"
        day = "2026-11-27"
        cases = [
            ("01.000.000/0001-01", official, day, "REGUL FDO", "", "Ações"),
            ("x01.000.000/0001-02", official, day, "REGUL FDO", "", "Ações"),
            ("01.000.000/0001-03", "https://sub.web.cvm.gov.br/reg.pdf", day, "REGUL FDO", "", "Ações"),
            ("01.000.000/0001-04", official, "2026-11-28", "REGUL FDO", "", "Ações"),
            ("01.000.000/0001-05", official, day, "UNRELATED", "", "Ações"),
            ("01.000.000/0001-06", official, day, "REGUL FDO", "reg.zip", "Ações"),
            ("01.000.000/0001-07", official, day, "REGUL FDO", "", "açÕES"),
            ("01.000.000/0001-08", "https://guest@web.cvm.gov.br/reg.pdf", day, "REGUL FDO", "", "Ações"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            funds = [(i, cnpj(i), "Gestor", "") for i in range(1, len(cases) + 1)]
            classes = [(i, f"010000000001{i:02}", FIF, row[-1], "") for i, row in enumerate(cases, 1)]
            path = registry(base / "reg.zip", funds, classes)
            with (base / "index.csv").open("w", encoding="latin-1", newline="") as stream:
                writer = csv.writer(stream, delimiter=";")
                writer.writerow(["CNPJ_FUNDO_CLASSE", "LINK_ARQ", "DT_RECEB", "TP_DOC", "NM_ARQ"])
                writer.writerows(row[:5] for row in cases)
            proc = subprocess.run([sys.executable, str(Path(__file__).with_name("select_br_classes.py")),
                                   "--registry", str(path), "--index", str(base / "index.csv"),
                                   "--start", day, "--end", day], check=True, capture_output=True, text=True)
        self.assertEqual([r["cnpj"] for r in json.loads(proc.stdout)], ["01000000000101"])
