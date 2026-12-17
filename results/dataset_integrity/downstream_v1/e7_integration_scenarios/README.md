# E7 — Controlled integration-scenario experiment

Decision-policy validation of the Level-2 evidence-integration layer. Each scenario asserts an *expected behaviour* — an `AIOriginAssessment` status, per-component polarity, and top-level verdict — and E7 records whether that expected behaviour was reproduced. This is NOT an accuracy or generalisation benchmark; a mismatch indicates an integration bug in the policy composition, not a modelling error.

* Scenarios exercised: **12**
* Expected scenario behaviours reproduced: **12 / 12**
* Level-1 threshold θ_I: **0.8790642619132996**
* Thesis-POC AI-origin TrustMark payload: `STDF-AI` (a dissertation-local semantic mapping — not defined by Adobe TrustMark; not recognised by external systems).
* Deliberately unmapped payload: `ROBUST-` (from the E1 robustness experiments — no AI-origin meaning).

| # | Scenario | Input type | Expected status | Observed status | Expected verdict | Observed verdict | Behaviour reproduced |
|---|----------|-----------|------------------|------------------|-------------------|-------------------|----------------------|
| 1 | `s01_inferential_only_ai` — Inferential-only AI support (I+). | simulated-policy | ai_supported | ai_supported | ai_generated | ai_generated | ✅ |
| 2 | `s02_no_evidence_inconclusive` — No evidence at all → INCONCLUSIVE. | simulated-policy | inconclusive | inconclusive | inconclusive | inconclusive | ✅ |
| 3 | `s03_mapped_watermark_alone` — TrustMark payload registered by the thesis POC mapping (STDF-AI) alone → W+ AI_SUPPORTED. | real-asset | ai_supported | ai_supported | ai_generated | ai_generated | ✅ |
| 4 | `s04_unmapped_watermark_alone` — TrustMark payload NOT registered by the thesis POC mapping (ROBUST-) alone → INCONCLUSIVE. | real-asset | inconclusive | inconclusive | inconclusive | inconclusive | ✅ |
| 5 | `s05_ai_labelled_hash_alone` — AI-labelled EXACT_MATCH against a real ephemeral registry → H+ AI_SUPPORTED. | real-asset | ai_supported | ai_supported | ai_generated | ai_generated | ✅ |
| 6 | `s06_camera_labelled_hash_alone` — Camera-labelled EXACT_MATCH → contradiction, no AI positive → INCONCLUSIVE. | real-asset | inconclusive | inconclusive | inconclusive | inconclusive | ✅ |
| 7 | `s07_untrusted_signer_c2pa` — UNTRUSTED_SIGNER C2PA claiming AI generation → supporting only, not decisive. | simulated-policy | inconclusive | inconclusive | inconclusive | inconclusive | ✅ |
| 8 | `s08_concordant_all_four` — Concordant AI evidence from all four components → AI_SUPPORTED. | hybrid (real watermark + hash; simulated trusted C2PA) | ai_supported | ai_supported | ai_generated | ai_generated | ✅ |
| 9 | `s09_contradictory_evidence` — AI positive (I+, W+) contradicted by camera hash → CONFLICTING_EVIDENCE. | real-asset | conflicting_evidence | conflicting_evidence | conflicting_evidence | conflicting_evidence | ✅ |
| 10 | `s10_ai_supported_face` — AI-supported (I+) + face indicator → Potential Deepfake verdict. | simulated-policy | ai_supported | ai_supported | deepfake | deepfake | ✅ |
| 11 | `s11_ai_supported_place` — AI-supported (I+) + place indicator → Potential Deepfake verdict. | simulated-policy | ai_supported | ai_supported | deepfake | deepfake | ✅ |
| 12 | `s12_conflict_with_face` — Conflicting evidence + face indicator → verdict stays Conflicting (not promoted). | real-asset | conflicting_evidence | conflicting_evidence | conflicting_evidence | conflicting_evidence | ✅ |

## Input types

* **real-asset** — the fixture is built end-to-end: PNG bytes written to disk, TrustMark payload embedded with the official `trustmark` library, hash registry loaded through `HashRegistry` on a real JSON file.
* **simulated-policy** — the fixture builds a typed component result directly (`ProvenanceResult`, `HashLookupResult`, …) and passes it to `assess_ai_origin`. Used where fabricating a real asset would require forging cryptographic trust (a trusted-signer C2PA chain), which E7 deliberately does not do.
* **hybrid** — a mixture of both, called out per scenario.

## Note on the TrustMark POC semantic mapping

The `STDF-AI` payload is treated as an AI-origin marker only because this dissertation's proof-of-concept registry says so (`src/genai_detection/watermark_module/ai_origin_watermarks.json`). Adobe TrustMark itself does not define this payload, does not carry any inherent AI-origin meaning, and no external system or verifier would recognise the mapping.

## Rerun

```bash
python -m src.genai_detection.evaluation.e7_integration_scenarios
```