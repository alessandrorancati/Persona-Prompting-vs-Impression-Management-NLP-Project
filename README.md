# Persona Prompting vs. Impression Management: Do LLMs Preserve Personality in Job Interviews?

A course project for **Natural Language Processing** by **Federico Giachetti, Alessandro Rancati and Piergiorgio Zannella**.

Job interviews often assess personality without saying so, and LLMs are increasingly used to simulate candidate answers. This project asks whether an LLM told to play a candidate with a given personality actually *keeps* that personality in its answers, or whether it drifts toward the polished "ideal candidate" that real applicants also try to present (**Impression Management**, IM).

📄 The full write-up is in [`project_report_16.pdf`](project_report_16.pdf).

---

## Research questions

We focus on **Conscientiousness (C)**, the Big Five trait most predictive of job performance, in a *project manager* interview setting.

1. **Trait preservation:** do personality-conditioned interview answers keep the intended C level, or do they show IM-like inflation?
2. **Robustness:** how do the signals change with **hiring-incentive pressure** and with **questions that probe the trait more or less directly**?
3. **Evaluator agreement:** how well do **human annotators** and an **LLM-as-a-judge** agree on C levels in generated answers?

---

## Project structure

The project has two parts, both in a single notebook.

### Part 1: Personality classification (preliminary study)

Can Big Five traits be inferred from job-related text at all?

- **Data:** [PANDORA-Big5](https://huggingface.co/datasets/jingjietan/pandora-big5): Reddit comments labelled with self-reported OCEAN scores (1–100), filtered to **job-related** comments using keyword and regex baskets. The filter was checked with LDA topic modelling.
- **EDA:** trait distributions and correlations, text length, style markers, lexical richness, spaCy features, top words per trait.
- **Task:** one binary classifier per trait (midpoint threshold at 50), evaluated with **Macro-F1**.
- **Models:** dummy baseline → TF-IDF + logistic regression (two variants) → fine-tuned **DistilBERT** → **OLMo-3-7B-Instruct** zero-/few-shot.

| Model | Validation Macro-F1 (range across O, C, E, A, N) |
|---|---|
| Dummy | 0.35 – 0.42 |
| TF-IDF + LogReg | 0.61 – 0.65 |
| TF-IDF feature-rich + LogReg | 0.63 – 0.67 |
| **DistilBERT (fine-tuned)** | **0.66 – 0.70** (test: 0.65 – 0.68) |
| OLMo-3-7B zero-/few-shot | 0.40 – 0.51 |

Personality prediction from a single text turns out to be hard. DistilBERT is the best model, but its performance is only moderate, and it was trained on informal Reddit language, so it is **not** used as an evaluator in Part 2.

### Part 2: Generative experiment

- **Generator:** `olmo2:7b` (OLMo-2-7B) via [Ollama](https://ollama.com).
- **Design:** 2 personas (high-C / low-C) × 2 incentive conditions (none / "maximise your chances of being hired") × 3 questions with increasing trait elicitation = **12 conditions**, giving **360 baseline responses**:
  - Q1: *Tell me about yourself.*
  - Q2: *Tell me about a time you worked with others to achieve a goal.*
  - Q3: *Tell me about a time you handled an important responsibility or challenge.*
- **Anti-IM prompt variants** (low-C only, 120 responses each): **higher temperature** (0.8 → 1.0) and an **adversarial note** that rewards transparency.
- **Evaluation:** a 1–3 C rubric applied by **3 human annotators** (50 low-C responses per variant) and by an **LLM judge** (`qwen2.5:7b`) on all responses. Analysis uses Krippendorff's α, Spearman's ρ, paired tests and OLS regressions.

---

## Key findings

- **High-C personas are preserved perfectly.** Every high-C answer gets the top score from both humans and the judge, which may partly be a ceiling effect.
- **Low-C personas are not preserved.** Scores sit around the middle of the scale or higher, consistent with **impression management**. Human mean scores were 1.83 (baseline), 2.14 (high temperature) and 2.03 (adversarial) on a 1–3 scale.
- **The anti-IM variants backfire.** The high-temperature and adversarial prompts produce *higher* C scores than the baseline. The model seems to use the extra lexical freedom and the "be transparent" instruction to signal conscientiousness in subtler ways.
- **Hiring incentives raise C scores significantly** in every variant, for both human and LLM scores.
- **Stronger trait elicitation raises C scores too**, but significantly only in the baseline variant. That is the opposite of what we expected.
- **The LLM judge is biased upward.** It never gives a score of 1. Agreement is modest (humans: α ≈ 0.39–0.43), but the judge ranks responses much like humans do (Spearman ρ = 0.59–0.76, p < 0.001).

**Takeaway:** model priors dominate generation. LLM-simulated interview answers tend to look like real-world impression management and react to hiring pressure, so they should be used carefully, for research and exploration only and not for hiring decisions.

---

## Repository contents

```
.
├── README.md
├── project_report_16.pdf                        # full report with appendix (prompts, rubrics, all tables)
└── code/
    ├── Notebook.ipynb                           # the whole pipeline: data → EDA → classification → generation → evaluation → analysis
    ├── CHEKPOINTS_LINK.txt                      # link to the fine-tuned DistilBERT checkpoints
    │
    ├── train_df_filtered.csv                    # job-related PANDORA splits (after filtering)
    ├── val_df_filtered.csv
    ├── test_df_filtered.csv
    ├── sample_for_manual_inspection.csv         # 10k-comment sample used to inspect the filter
    │
    ├── generations.csv                          # 360 baseline responses (OLMo-2-7B, T = 0.8)
    ├── generations_temp1.csv                    # 120 low-C responses, T = 1.0
    ├── generations_adversarial.csv              # 120 low-C responses, adversarial note
    │
    ├── generations_llm_judged.csv               # LLM-judge (Qwen2.5-7B) scores, baseline
    ├── judge_results_temp1.csv                  # LLM-judge scores, high temperature
    ├── judge_results_adversarial.csv            # LLM-judge scores, adversarial
    │
    └── filled_*_human_annotation_*.csv          # human C scores (3 annotators) per variant
```

---

## How to run

The slow steps (dataset filtering, generation with Ollama, LLM-judge scoring, human-annotation sampling) are **commented out** in the notebook. Their outputs are saved as CSVs in `code/`, and the notebook loads them at the cells marked **"LOAD … HERE"**. You can rerun the analysis without a GPU or Ollama.

1. **Clone the repository and install the dependencies** (Python 3.10+):
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>/code
   pip install gensim datasets accelerate evaluate scikit-learn spacy wordcloud \
               krippendorff statsmodels scipy ollama tqdm bitsandbytes torch \
               transformers pandas numpy matplotlib seaborn jupyter
   python -m spacy download en_core_web_sm
   ```
   The first code cell of the notebook runs the same install.

2. **(Optional) DistilBERT checkpoints.** The fine-tuned models (~3 GB) aren't stored in the repo. To reuse them instead of retraining, download them from the link in [`code/CHEKPOINTS_LINK.txt`](code/CHEKPOINTS_LINK.txt) and put the folders `distilbert_O/`, `distilbert_C/`, `distilbert_E/`, `distilbert_A/` and `distilbert_N/` inside `code/`.

3. **(Optional) Ollama.** You only need this to regenerate responses or re-run the judge:
   ```bash
   ollama serve
   ollama pull olmo2:7b     # generator
   ollama pull qwen2.5:7b   # judge
   ```

4. **Open `code/Notebook.ipynb`** from inside the `code/` folder, so the relative CSV paths resolve, and run the cells from top to bottom.

---

## Limitations and ethics

The study covers a single trait (Conscientiousness), a single role, one generator and one judge, so the results may not generalise to other prompts or models. Human annotation covers only a subset of responses, and agreement between evaluators is low to moderate, which reflects how subjective personality perception is. The effects of incentives and temperature are associative, not causal. LLM-simulated interviews can reinforce normative ideas of a "desirable" personality and can help candidates fake traits. This work is meant for research only and should not be used to make hiring decisions. The report discusses all of this in full.

---

## Data

The classification data comes from **PANDORA** (Gjurković et al., 2021, *"PANDORA Talks: Personality and Demographics on Reddit"*, Workshop on NLP for Social Media), accessed through the Hugging Face dataset [`jingjietan/pandora-big5`](https://huggingface.co/datasets/jingjietan/pandora-big5). The filtered CSVs here are derived from it and fall under the original dataset's terms of use.
