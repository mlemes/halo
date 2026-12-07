# Fund Terms Review (post-training track)

Our own code for the Fund Terms Review entry, kept apart from Halo so each part keeps its license.

- `dataset/`: the pipeline that collects fund filings, converts them to Markdown and generates the SFT cases. See `dataset/README.md` and `dataset/TRAINING_DATASET.md`. The case generator and assembler are in `dataset/casegen-pipeline/` (`casegen/prompts.py` holds the reviewer prompt; `python3 -m casegen.assemble` builds the splits).
- `eval/`: `fteval`, the evaluation framework that scores a model on the held-out cases. See `eval/README.md`.

Everything in `fund_terms/` is licensed under Apache-2.0 (`fund_terms/LICENSE`). Changes to Halo itself, outside this folder, are under the Halo License (`LICENSE` at the repository root).

The datasets and the trained model are published on the Hugging Face Hub, not committed here. `competition/SUBMISSION.md` lists them with their revisions.
