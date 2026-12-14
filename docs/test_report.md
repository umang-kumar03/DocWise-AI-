> This earlier record predates the [live pilot and model validation](live_validation.md).

# Test execution report

> **Original project record.** See [cloud validation](cloud_validation.md) for the current test run, extra PDFs, deployment status and remaining limitations.

Generated 2026-12-14 15:13 by `scripts/write_test_report.py` (Python 3.13.18, CPU only, GEMINI_API_KEY NOT set).

**Executed: 71 · Passed: 69 · Failed: 0 · Skipped: 2** (wall time 22 s)

The LLM is mocked (scripted responses) in all non-live tests: they verify routing, retrieval, gating, citation handling, calculator integration, API and UI wiring — **not** live Gemini answer quality. Live tests are skipped without a key.

| Test module | Test | Result | s |
|---|---|---|---|
| tests.end_to_end.test_workflows | test_01_upload_and_factual_question | passed | 7.0 |
| tests.end_to_end.test_workflows | test_02_research_paper_summary | passed | 0.2 |
| tests.end_to_end.test_workflows | test_03_revenue_growth_calculation | passed | 0.5 |
| tests.end_to_end.test_workflows | test_04_graph_question | passed | 0.5 |
| tests.end_to_end.test_workflows | test_05_compare_multiple_pdfs | passed | 0.3 |
| tests.end_to_end.test_workflows | test_06_unanswerable_question | passed | 0.2 |
| tests.end_to_end.test_workflows | test_07_conversational_follow_up | passed | 0.6 |
| tests.end_to_end.test_workflows | test_08_unseen_educational_document | passed | 0.2 |
| tests.end_to_end.test_workflows | test_09_invalid_pdf_rejected | passed | 0.0 |
| tests.end_to_end.test_workflows | test_10_removed_document_not_retrieved | passed | 0.5 |
| tests.end_to_end.test_workflows | test_11_document_prompt_injection | passed | 0.2 |
| tests.end_to_end.test_workflows | test_12_session_isolation | passed | 0.2 |
| tests.integration.test_api | test_api_end_to_end | passed | 0.8 |
| tests.integration.test_api | test_api_rejects_bad_input | passed | 0.0 |
| tests.integration.test_api | test_api_session_isolation | passed | 0.2 |
| tests.integration.test_gemini_live | test_gemini_text_and_image | skipped (GEMINI_API_KEY not set – live Gemini not tested) | 0.0 |
| tests.integration.test_gemini_live | test_live_end_to_end_growth | skipped (GEMINI_API_KEY not set – live Gemini not tested) | 0.0 |
| tests.integration.test_pipeline | test_upload_to_index | passed | 1.0 |
| tests.integration.test_pipeline | test_index_to_retrieval_with_citation_metadata | passed | 1.0 |
| tests.integration.test_pipeline | test_retrieval_to_answer_generation | passed | 1.1 |
| tests.integration.test_pipeline | test_duplicate_upload_detected | passed | 0.9 |
| tests.integration.test_pipeline | test_workspace_persistence_reload | passed | 0.9 |
| tests.integration.test_pipeline | test_graph_analysis_sends_page_image | passed | 1.0 |
| tests.integration.test_pipeline | test_multi_document_comparison | passed | 0.4 |
| tests.integration.test_streamlit_app | test_app_renders_empty_state | passed | 1.0 |
| tests.integration.test_streamlit_app | test_app_chat_flow_with_document | passed | 0.7 |
| tests.unit.test_chunking | test_fixed_chunks_respect_size_overlap_and_pages | passed | 0.0 |
| tests.unit.test_chunking | test_recursive_chunks_follow_sections | passed | 0.0 |
| tests.unit.test_chunking | test_tables_become_structured_chunks_with_header | passed | 0.4 |
| tests.unit.test_chunking | test_truncation_report | passed | 0.0 |
| tests.unit.test_citations_metrics_prompts | test_citation_verification_removes_fake_ids | passed | 0.0 |
| tests.unit.test_citations_metrics_prompts | test_prompt_wraps_and_sanitises_sources | passed | 0.0 |
| tests.unit.test_citations_metrics_prompts | test_retrieval_metrics | passed | 0.0 |
| tests.unit.test_citations_metrics_prompts | test_answer_metrics | passed | 0.0 |
| tests.unit.test_citations_metrics_prompts | test_ndcg_never_exceeds_one_when_several_chunks_cover_one_gold_item | passed | 0.0 |
| tests.unit.test_citations_metrics_prompts | test_budget_matched_recall_respects_word_budget | passed | 0.0 |
| tests.unit.test_models | test_minilm_and_bge_embeddings_are_normalised | passed | 0.5 |
| tests.unit.test_models | test_cross_encoder_prefers_relevant_passage | passed | 0.0 |
| tests.unit.test_numeric | test_revenue_growth_example_from_spec | passed | 0.0 |
| tests.unit.test_numeric | test_operations[cagr-vals0-33.88659001643391] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[sum-vals1-6.5] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[average-vals2-3] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[difference-vals3-140] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[ratio-vals4-0.2] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[profit_margin-vals5-20.0] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[maximum-vals6-9] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[minimum-vals7-1] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[median-vals8-3] | passed | 0.0 |
| tests.unit.test_numeric | test_operations[std_dev-vals9-2.1380899] | passed | 0.0 |
| tests.unit.test_numeric | test_unverified_operand_flagged | passed | 0.0 |
| tests.unit.test_numeric | test_unit_mismatch_rescaled_and_percent_mix_rejected | passed | 0.0 |
| tests.unit.test_numeric | test_math_errors[bad0] | passed | 0.0 |
| tests.unit.test_numeric | test_math_errors[bad1] | passed | 0.0 |
| tests.unit.test_numeric | test_math_errors[bad2] | passed | 0.0 |
| tests.unit.test_numeric | test_unknown_operation_and_bad_values | passed | 0.0 |
| tests.unit.test_numeric | test_safe_arithmetic_blocks_code | passed | 0.0 |
| tests.unit.test_numeric | test_number_parsing_and_evidence_check | passed | 0.0 |
| tests.unit.test_numeric | test_finqa_program_executor | passed | 0.0 |
| tests.unit.test_retrieval_components | test_rrf_math | passed | 0.0 |
| tests.unit.test_retrieval_components | test_bm25_and_tokenizer | passed | 0.0 |
| tests.unit.test_retrieval_components | test_faiss_dense_index | passed | 0.0 |
| tests.unit.test_retrieval_components | test_hybrid_retriever_and_doc_filter | passed | 0.0 |
| tests.unit.test_validation_and_parsing | test_valid_pdf_passes | passed | 0.0 |
| tests.unit.test_validation_and_parsing | test_invalid_pdfs_rejected[encrypted-encrypted] | passed | 0.0 |
| tests.unit.test_validation_and_parsing | test_invalid_pdfs_rejected[corrupted-corrupted] | passed | 0.0 |
| tests.unit.test_validation_and_parsing | test_invalid_pdfs_rejected[not_pdf-not_a_pdf] | passed | 0.0 |
| tests.unit.test_validation_and_parsing | test_extension_size_and_empty_checks | passed | 0.0 |
| tests.unit.test_validation_and_parsing | test_text_extraction_and_page_metadata | passed | 0.4 |
| tests.unit.test_validation_and_parsing | test_table_detection_preserves_rows_and_units | passed | 0.3 |
| tests.unit.test_validation_and_parsing | test_chart_page_flagged_visual_and_rendered | passed | 0.4 |
| tests.unit.test_validation_and_parsing | test_cleaning_removes_headers_footers_and_hyphens | passed | 0.3 |

Command: `python -m pytest -q`
