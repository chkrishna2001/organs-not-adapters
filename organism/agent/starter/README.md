# Your folder

- `data/`: what the user gave you, and what you ask for, lands here.
- `tinylm.py`: the organ (a small byte-level language model) and its tokenizer. The gate builds your organ with the original copy.
- `train.py`: trains an organ from a data file of {"input", "output"} lines. Read it before changing its settings.
- `predict.py organ FILE`: exact-match score of an organ on a file, with misses.
- `corellm.py`: lets a script ask you (the core) many things at once: making inputs, labelling, checking.
- `GUIDE.md`: notes on building an organ from a user's examples (written for an older tool set; the ideas hold).

Using the tools:

    python train.py --data FILE [FILE ...] --out organ     writes organ/organ.pt
                    [--refuse FILE ...]                    files of requests to answer REFUSE (rows with only "input")
    python predict.py organ FILE                           scores it on a file
    SUBMIT organ                                           hands organ/organ.pt to the gate

A training file holds {"input": ..., "output": ...} rows. `organ.pt` is a binary checkpoint: `train.py` writes it; a text
file of that name cannot be loaded.

More tools, each one file you can read and change (`python FILE --help`):

    prep.py       builds a training file from the files you have (answered, to refuse, labelled by you), can set examples
                  aside, and reports duplicates, conflicting answers and what is in the file
    gatecheck.py  scores an organ on requests you hold, in the two ways the gate does, and shows what each confidence floor does
    label.py      has the core read requests and give the answer the examples show, and scores that on answers kept back
    facts.py      measured facts from earlier work, with their limits

Facts about the organ: it reads bytes; input plus answer must fit its context (1,024 bytes by default, `--context`). It knows
only what its training data shows. It was never pretrained.

There is no internet and no other model, so nothing can be installed or downloaded. Python has torch and the standard
library. `original/` holds untouched copies of the starter scripts.
