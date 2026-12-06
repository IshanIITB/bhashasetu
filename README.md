# BhashaSetu

WiDS project roadmap for translating English educational content into Bhojpuri and Awadhi using Transformers.

The goal is to make short learning materials accessible in these languages while studying low-resource machine translation. Bhojpuri is the primary training task; Awadhi begins as a baseline and evaluation extension. Start with one domain, such as school science or digital literacy, and Devanagari output.

**Status:** Project proposal and roadmap. Model code, datasets, experiments, and a working demo are planned deliverables.

## Research question

How much can a small encoder–decoder Transformer learn from limited parallel data, and how does transfer learning change educational translation quality?

## Project proposal

BhashaSetu explores low-resource machine translation for making English educational content accessible in Bhojpuri and Awadhi. We will implement a compact encoder–decoder Transformer, curate parallel text, and compare its translations with a pretrained multilingual model. Evaluation will combine automatic metrics with native-speaker assessment of meaning, readability, and language authenticity. Deliverables include a translation demo, reproducible experiments, and an analysis of limitations.

## Six week roadmap

This is a proposed schedule to adapt with the project mentor.

| Week | Work | Deliverable |
| --- | --- | --- |
| 1 | Review PyTorch, embeddings, attention, and sequence translation. Run pretrained NLLB on both languages. Identify native-speaker reviewers and choose a domain. | Baseline notebook, scope, initial error examples |
| 2 | Inspect parallel data and reuse terms. Clean and deduplicate text; split by source document. Prepare human-reviewed evaluation examples. | Data pipeline, dataset card, frozen evaluation set |
| 3 | Implement a small Transformer, positional encoding, padding masks, causal masks, teacher forcing, and decoding. Overfit a tiny batch to verify correctness. | Working training and inference code |
| 4 | Train the small model, inspect validation translations, and compare with untouched NLLB. Run one controlled architecture or tokenization experiment. | Experiment table and checkpoints |
| 5 | If resources permit, fine-tune NLLB on curated educational pairs. Collect native-speaker judgments and analyse errors. | Automatic scores, human evaluation, error analysis |
| 6 | Build and test the demo, document reproducibility, and prepare the report and presentation. | Demo, repository, report, slides |

## Model strategy

| Model | Purpose | Priority |
| --- | --- | --- |
| Small Transformer trained from scratch | Understand the architecture and establish a learning baseline | Core |
| Pretrained NLLB-200 distilled 600M | Establish a stronger translation baseline | Core |
| Fine-tuned NLLB | Study domain adaptation with curated examples | Extension |

The [NLLB model card](https://huggingface.co/facebook/nllb-200-distilled-600M/blob/main/README.md) lists Awadhi (`awa_Deva`) and Bhojpuri (`bho_Deva`). It describes a research model under CC BY-NC 4.0; account for those terms when distributing or using model artifacts.

[IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) is useful background, but its published supported-language list does not directly include Bhojpuri or Awadhi. An English-to-Hindi translation is not a substitute for either target language.

### Starting configuration for the small model

These are initial experiment settings, to adjust after inspecting dataset size and memory use.

| Component | Starting choice |
| --- | --- |
| Architecture | Encoder–decoder Transformer |
| Encoder and decoder | 3 layers each |
| Hidden dimension | 256 |
| Attention heads | 4 |
| Feed-forward dimension | 1,024 |
| Dropout | 0.1 |
| Tokenizer | SentencePiece trained only on training text |
| Vocabulary | Around 8,000 subword tokens |
| Maximum length | 128 tokens initially |
| Loss | Cross-entropy ignoring padding |
| Optimizer | AdamW with warm-up |
| Checkpoint selection | Validation chrF++ |

Begin with a Bhojpuri-only model. Add a shared model with target-language tags only if both datasets are usable. Retain the original tokenizer when adapting NLLB.

## Data plan

Supervised training requires parallel examples: an English sentence and a translation preserving its meaning. Monolingual text alone does not provide those pairs.

Starting points:

- [Indian low-resource language resources](https://github.com/kmi-linguistics/indianlr): research leads for both languages; some corpora require contacting their authors.
- [English–Bhojpuri translation research](https://aclanthology.org/2025.wmt-1.38.pdf): describes a curated parallel corpus of approximately 30,000 pairs. Confirm access and reuse terms before planning around it.
- [Community English–Bhojpuri dataset](https://huggingface.co/datasets/nilayshenai/English-Bhojpuri_Translation_Dataset): inspect provenance, actual size, alignment, and language quality before use.

Aim to create 100–200 human-translated educational evaluation sentences per language, subject to reviewer availability. This is a project target, not a claim about available data. Keep validation examples separate from the final test set.

Suggested record format:

```json
{
  "en": "English source sentence",
  "target": "Native-speaker-reviewed translation",
  "language": "bho",
  "domain": "school_science",
  "source_id": "lesson_001",
  "provenance": "human_translation",
  "reviewed": true
}
```

Data preparation requirements:

- Record source, reuse terms, language variety, and review status.
- Deduplicate before splitting; split by source document to reduce leakage.
- Keep the final human test set out of training and model selection.
- Mark synthetic translations explicitly and keep them separate from human references.
- Choose regional and spelling conventions with native-speaker reviewers.
- Normalize conservatively, preserving valid language forms and script distinctions.
- If Awadhi training data remains insufficient, complete the Bhojpuri training study and retain Awadhi as a baseline-and-evaluation extension.

## Evaluation

Report each language separately and compare systems on the same held-out examples.

| Measure | Purpose |
| --- | --- |
| chrF++ | Character-level overlap with references |
| BLEU through SacreBLEU | Complementary translation metric with recorded scoring configuration |
| Meaning preservation, 1–5 | Whether the source explanation survives |
| Naturalness, 1–5 | Whether native speakers find output readable |
| Language authenticity | Hindi drift, code mixing, and regional appropriateness |
| Terminology checks | Consistency and correctness of educational concepts |
| Latency and memory | Practical demo requirements |

Where possible, hide model identities during human comparisons. Inspect negation, numbers, names, omitted facts, and invented explanations. Record reviewer count, instructions, and disagreements. Do not describe BLEU or chrF++ as percentage translation accuracy.

Keep an experiment log with dataset versions, split identifiers, random seeds, configuration, software versions, hardware, training cost, and metrics. A small model performing poorly is still a useful finding when evaluated honestly.

## Demo plan

Build a Gradio or Streamlit interface with English text input, a target-language selector, side-by-side source and translation, downloadable text, and optional correction collection with consent. Translate short paragraphs sentence by sentence and test whether important context is lost.

Label output as experimental. Preserve the original meaning; any added glossary or simplified explanation should be visibly separate from the translation.

## Implementation plan

Suggested stack: Python, PyTorch, Hugging Face Transformers and Datasets, SentencePiece, SacreBLEU, pandas, and Gradio.

Planned layout; these implementation files have not yet been created:

```text
bhashasetu/
├── configs/
├── data/README.md
├── notebooks/
├── src/
│   ├── prepare_data.py
│   ├── tokenizer.py
│   ├── model.py
│   ├── train.py
│   ├── translate.py
│   └── evaluate.py
├── app.py
├── requirements.txt
└── README.md
```

Plan for GPU access during training and profile a short run before selecting batch size or a pretrained-model adaptation method. Secure native-speaker review time early. Keep raw data and large checkpoints outside ordinary Git history; distribute only artifacts with appropriate reuse rights.

## Completion checklist

- [ ] Confirm domain, language varieties, reviewers, and compute access.
- [ ] Audit dataset provenance, quality, and reuse terms.
- [ ] Freeze document-separated validation and test sets.
- [ ] Run the pretrained baseline for both target languages.
- [ ] Implement and train the small Bhojpuri Transformer.
- [ ] Compare automatic metrics and native-speaker judgments.
- [ ] Document failures and limitations with concrete examples.
- [ ] Deliver a runnable demo and reproducible instructions.
- [ ] Prepare the final report and presentation.
- [ ] Optional: fine-tune NLLB and extend training to Awadhi.

Minimum successful submission: a working Bhojpuri translation pipeline, small Transformer implementation, NLLB comparison, documented data and evaluation, native-speaker feedback, and a runnable demo.
