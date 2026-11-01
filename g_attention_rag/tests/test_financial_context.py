"""Regression tests for company, period, and table-page financial retrieval."""

import unittest

import networkx as nx

from src.claim_retrieval import (
    retrieve_evidence_chunks,
    retrieve_with_traversal_details,
)
from src.financial_context import (
    company_key_from_query,
    financial_document_scope,
    requested_report_period,
)
from src.traversal_types import match_nodes


class FinancialContextTest(unittest.TestCase):
    def test_company_alias_and_fiscal_period_scope(self):
        state = {
            "documents": {
                "info24": {"source_name": "InfoEdge_2024_Q4__annual.pdf"},
                "info25": {"source_name": "InfoEdge_2025_Q4__annual.pdf"},
                "nykaa25": {"source_name": "NYKAA_2025_Q4__annual.pdf"},
                "tata26q1": {
                    "source_name": "Tata Consumer Products_2026_Q1__June.pdf",
                },
            },
        }

        self.assertEqual(company_key_from_query("TCPL June 2025 revenue"), "tata_consumer")
        self.assertEqual(
            requested_report_period("Tata Consumer quarter ended June 2025"),
            (2026, 1),
        )
        selected, _ = financial_document_scope(
            state, "Info Edge consolidated revenue in FY2025",
        )
        self.assertEqual(selected, {"info25"})
        selected, _ = financial_document_scope(
            state, "TCPL revenue for quarter ended June 2025",
        )
        self.assertEqual(selected, {"tata26q1"})

    def test_financial_evidence_keeps_table_headings_and_values_together(self):
        state = {
            "documents": {
                "old": {
                    "source_name": "InfoEdge_2024_Q4__annual.pdf",
                    "text": (
                        "[Page 1]\nRevenue from operations Total Income "
                        "Year ended 31/03/2024 20,000.00"
                    ),
                },
                "target": {
                    "source_name": "InfoEdge_2025_Q4__annual.pdf",
                    "text": (
                        "[Page 1]\nIndependent auditor report and review.\n"
                        "[Page 2]\nParticulars Revenue from operations Total Income "
                        "Year ended 31/03/2025 28,495.51 10,732.47"
                    ),
                },
            },
            "chunks": {},
        }

        evidence = retrieve_evidence_chunks(
            state,
            entity_anchors=["Info Edge"],
            relation_anchors=["revenue", "FY2025"],
            query_text="What was Info Edge consolidated revenue in FY2025?",
        )

        self.assertTrue(evidence)
        self.assertEqual(evidence[0]["source_name"], "InfoEdge_2025_Q4__annual.pdf")
        self.assertEqual(evidence[0]["page"], 2)
        self.assertIn("Revenue from operations", evidence[0]["text"])
        self.assertIn("28,495.51", evidence[0]["text"])

    def test_later_report_can_corroborate_an_ocr_damaged_prior_year_number(self):
        state = {
            "documents": {
                "target": {
                    "source_name": "Jindal Stainless Limited_2025_Q4__annual.pdf",
                    "text": (
                        "[Page 1]\nRevenue from operations Year ended "
                        "31/03/2025 39.31221"
                    ),
                },
                "comparative": {
                    "source_name": "Jindal Stainless Limited_2026_Q1__quarterly.pdf",
                    "text": (
                        "[Page 2]\nRevenue from operations Year ended "
                        "March 31, 2025 39,312.21 42,117.90"
                    ),
                },
                "wrong_period": {
                    "source_name": "Jindal Stainless Limited_2026_Q1__quarterly.pdf",
                    "text": (
                        "[Page 3]\nRevenue from operations quarter ended "
                        "June 30, 2025 42,400.00"
                    ),
                },
            },
            "chunks": {},
        }

        evidence = retrieve_evidence_chunks(
            state,
            entity_anchors=["Jindal Stainless"],
            relation_anchors=["revenue"],
            query_text="What was Jindal Stainless consolidated revenue in FY2025?",
        )

        comparative_pages = [
            item for item in evidence
            if item["source_name"].endswith("2026_Q1__quarterly.pdf")
        ]
        self.assertTrue(comparative_pages)
        self.assertTrue(any("39,312.21" in item["text"] for item in comparative_pages))
        self.assertFalse(any("June 30, 2025" in item["text"] for item in comparative_pages))

    def test_brand_name_does_not_fuzzy_match_a_product_name(self):
        graph = nx.MultiDiGraph()
        graph.add_node("nykaa_fashion", canonical_name="Nykaa Fashion", aliases=[])
        self.assertEqual(match_nodes(graph, ["Nykaa"]), [])
        graph.add_node("albert_einstein", canonical_name="Albert Einstein", aliases=[])
        self.assertEqual(match_nodes(graph, ["Einstein"])[0]["node_id"], "albert_einstein")

    def test_financial_query_does_not_fall_back_to_a_metric_node(self):
        graph = nx.MultiDiGraph()
        graph.add_node("revenue", canonical_name="Revenue", aliases=[])
        state = {
            "graph": graph,
            "claims": {},
            "chunks": {},
            "documents": {
                "nykaa25": {
                    "source_name": "NYKAA_2025_Q4__annual.pdf",
                    "text": (
                        "[Page 4]\nRevenue from operations 7,949.82 "
                        "for year ended 31 March 2025."
                    ),
                },
            },
        }

        result = retrieve_with_traversal_details(
            state,
            entity_anchors=["Nykaa"],
            relation_anchors=["revenue"],
            query_text="What was Nykaa consolidated revenue in FY2025?",
        )

        self.assertEqual(result["matched_nodes"], [])
        self.assertEqual(result["evidence_chunks"][0]["source_name"], state["documents"]["nykaa25"]["source_name"])
        self.assertIn("7,949.82", result["evidence_chunks"][0]["text"])


if __name__ == "__main__":
    unittest.main()
