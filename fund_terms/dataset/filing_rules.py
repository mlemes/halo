"""Dated primary sources for the two issues in the Fund Terms Review pilot."""

from datetime import date


def rules_for(jurisdiction, filed_on):
    """Describe the evidence to archive for this review date. See DATASET_PLAN.md."""
    as_of = date.fromisoformat(filed_on)
    if jurisdiction == "US":
        rule = {
            "jurisdiction": "US", "as_of": filed_on, "rule_id": "17-cfr-270.23c-3-b5",
            "official_url": f"https://www.ecfr.gov/api/versioner/v1/full/{as_of}/title-17.xml"
                            "?part=270&section=270.23c-3",
            "locator": "17 CFR 270.23c-3(b)(5), including exceptions (i) and (ii)",
            "reuse_terms": "U.S. federal regulatory text",
            "scope": "Ordinary interval-fund repurchases. Check for fund-specific exemptive relief.",
            "applicability": "Verify the fund type, offer conditions and any exemptive order before labeling.",
        }
        if filed_on == "2019-03-05":
            rule["expected_sha256"] = "dbc11d8a3c987c02d7e468c254e7e02c1a4c892f39d38a6017ff7c30b1aa8816"
        return [rule]

    if jurisdiction != "BR":
        raise ValueError(f"Unsupported jurisdiction: {jurisdiction}")
    if as_of < date(2023, 10, 2):
        return []

    # The source note verifies this provision on the pilot date. Other dates
    # need a fresh amendment/transition check before these texts can label a case.
    common = {
        "jurisdiction": "BR", "as_of": filed_on, "reuse_terms": "Official normative text",
        "scope": "Ordinary redemption of open and closed classes under CVM 175.",
        "wording_status": "checked for the pilot issue" if filed_on == "2026-02-13" else "requires amendment review",
        "applicability": "Verify the class, transition provisions and redemption conditions before labeling.",
        "amendment_catalog": "https://conteudo.cvm.gov.br/legislacao/resolucoes/resol175.html",
    }
    base = "https://conteudo.cvm.gov.br/export/sites/cvm/legislacao/resolucoes/anexos/100/"
    return [
        {**common, "rule_id": "cvm-175-art5-par7", "locator": "CVM 175, parte geral, art. 5º §7º I–II",
         "official_url": base + "resol175.pdf", "published_on": "2022-12-28", "effective_on": "2023-10-02",
         "expected_sha256": "49c48a75acc908146821141757348e435b7c964942ab05ea691a357f4519754d"},
        {**common, "rule_id": "cvm-181-commencement", "locator": "CVM 181, art. 1º amending CVM 175 art. 140",
         "official_url": base + "resol181.pdf", "published_on": "2023-03-30",
         "expected_sha256": "dabe624e84151385f8c6b75991ac2353e92a8c02e4c5e9cd9f21801be31adc6c"},
    ]
