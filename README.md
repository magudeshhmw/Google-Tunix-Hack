# Aletheia

**A reasoning model that shows its work, checks it, then votes on the answer.**

Language models often sound sure when they are wrong. Aletheia explores a simple fix: make the model write out its reasoning, verify it, and only then answer. At question time it reasons four separate times, and the most common answer wins. Built for the Google Tunix Hackathon.

<p align="center"><img src="docs/card.svg" width="420" alt="Aletheia: four lines of reasoning meet in one agreed answer"></p>

> **Status: hackathon prototype.** The training and voting scripts are here. Trained weights and benchmark results are not. The limits are listed below.

## How it answers

```mermaid
flowchart LR
    Q([Question]) --> A[Path 1]
    Q --> B[Path 2]
    Q --> C[Path 3]
    Q --> D[Path 4]
    A & B & C & D --> V{{Majority vote}}
    V --> R([Answer])
```

Each path is asked to follow the same structure:

```xml
<reasoning>    Work through the problem step by step.  </reasoning>
<verification> Put the answer back in and check it.     </verification>
<answer>       Only then, answer.                       </answer>
```

## What's inside

| File | What it does |
| :-- | :-- |
| `dataset_generator.py` | Writes pairs of answers: one with a real check, one that just says "looks good" |
| `train_tpu.py` | Fine-tunes Gemma 2 2B with LoRA to use the structure above |
| `train_dpo.py` | Second training stage, on the well-checked answers |
| `inference.py` | Reasons four times and takes a majority vote |
| `model_config.py` | Model, LoRA and TPU settings |

**Built with:** Gemma 2 2B, KerasNLP, JAX and LoRA, set up for a Kaggle TPU.

## Run it

You need access to Gemma on Kaggle and a TPU or a large GPU.

```bash
git clone https://github.com/magudeshhmw/Google-Tunix-Hack.git
cd Google-Tunix-Hack
pip install keras keras-nlp jax

python train_tpu.py    # stage 1: learn the structure
python train_dpo.py    # stage 2: train on well-checked answers
python inference.py    # reason four ways and vote
```

## Known limits

- **Preference training isn't finished.** `train_dpo.py` learns from the good answers only. It doesn't use the rejected ones yet, so it is not full DPO.
- **The voting script loads the base model.** Load your trained weights in `inference.py` to test your own run.
- **The training data is small.** It is generated from a few maths, coding and logic templates.

---

Built by [Magudeshwaran H](https://magudeshhmw.github.io).
